"""Causal target decoding with a cropped KV prefix."""


class CachedTarget:
    """Keep the accepted Qwen KV prefix and process the correction on the next call."""

    def __init__(self, model, prompt, *, check_finite=False):
        self.model = model
        self.check_finite = check_finite
        self.cache = None
        self.next_token = self.forward(prompt)[-1]
        self.pending = []

    def forward(self, tokens):
        import torch

        ids = torch.tensor([tokens], device=self.model.device)
        result = self.model(ids, past_key_values=self.cache, use_cache=True,
                            logits_to_keep=len(tokens) if self.cache is not None else 1)
        if self.check_finite and not torch.isfinite(result.logits).all():
            raise FloatingPointError("Non-finite target logits in FP16")
        self.cache = result.past_key_values
        return result.logits[0].argmax(dim=-1).tolist()

    def verify(self, proposal, eos, remaining):
        from .verdict import decide

        cached = self.cache.get_seq_length()
        top1 = self.forward(self.pending + proposal)
        if not self.pending:
            top1.insert(0, self.next_token)
        decision = decide(proposal, top1, eos, remaining)
        committed = decision["committed_tokens"]
        accepted = min(decision["accepted_draft"], len(committed))
        self.cache.crop(cached + len(self.pending) + accepted)
        self.pending = committed[accepted:]
        return decision
