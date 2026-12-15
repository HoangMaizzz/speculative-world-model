"""Tree verification on a committed KV prefix."""
import torch

from .cached_target import CachedTarget
from .verdict import decide, until_eos
from .tokens import longest_prefix


def ids_tensor(model, tokens):
    return torch.tensor([tokens], device=model.device)


class LiveTarget(CachedTarget):
    def check(self, prefix, draft, branch, position, eos, remaining, collect):
        """Score both paths with ancestor attention and compact the chosen KV."""
        model = self.model
        base = self.cache.get_seq_length()
        pending = len(self.pending)
        chain_end = pending + len(draft)
        query = self.pending + draft + branch
        settings = {}
        if branch:
            size = len(query)
            blocked = torch.ones((size, size), dtype=torch.bool, device=model.device).triu(1)
            blocked[chain_end:, pending + position:chain_end] = True
            mask = torch.zeros((1, 1, size, base + size), dtype=model.dtype, device=model.device)
            mask[..., base:].masked_fill_(blocked, torch.finfo(model.dtype).min)
            branch_begin = base + pending + position
            positions = list(range(base, base + chain_end)) + list(range(branch_begin, branch_begin + len(branch)))
            settings = dict(attention_mask=mask, position_ids=ids_tensor(model, positions))
        output = model(ids_tensor(model, query), past_key_values=self.cache, use_cache=True,
                       logits_to_keep=len(query), **settings)
        self.cache = output.past_key_values
        logits = output.logits[0]
        predictions = logits.argmax(-1).tolist()
        shifted = predictions[pending - 1:chain_end] if pending else [self.next_token] + predictions[:chain_end]
        decision = decide(draft, shifted, eos, remaining)
        rejected = decision["first_rejection"]
        baseline = decision["committed_tokens"]
        emitted, accepted = baseline, min(len(baseline), decision["accepted_draft"])
        matched = 0
        if branch and rejected == position and branch[0] == shifted[position]:
            after = predictions[chain_end:]
            matched = longest_prefix(branch, [shifted[position]] + after)
            extension = branch[:matched]
            if extension[-1] not in eos:
                extension.append(after[matched - 1])
            emitted = until_eos(draft[:position] + extension, eos)[:remaining]
            matched = min(matched, len(emitted) - position)
            accepted = position + matched
            keep_start = base + pending + position
            source = base + chain_end
            for states in (self.cache.key_cache, self.cache.value_cache):
                for tensor in states:
                    tensor[..., keep_start:keep_start + matched, :].copy_(
                        tensor[..., source:source + matched, :].clone())

        previous = None
        if rejected is not None and not matched:
            suffix = until_eos(draft[rejected + 1:], eos, include=False)
            left = (prefix + draft[:rejected + 1])[-5:]
            probs = []
            if collect and suffix:
                start = pending + rejected
                rows = logits[start:start + len(suffix)].float()
                _, top_ids = rows.topk(32, dim=-1)
                top_probs = rows.softmax(dim=-1).gather(1, top_ids)
                probs = [dict(zip(i, p)) for i, p in zip(top_ids.tolist(), top_probs.tolist(), strict=True)]
            previous = (rejected, left, suffix, probs)

        self.cache.crop(base + pending + accepted)
        self.pending = emitted[accepted:]
        return emitted, accepted, matched, len(emitted) - len(baseline), previous
