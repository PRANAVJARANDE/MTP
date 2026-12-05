"""Errors raised by the native Nova proving boundary."""


class ProverUnavailable(RuntimeError):
    """The genuine proving backend cannot run."""


class ProofGenerationError(RuntimeError):
    """The native prover rejected a witness or failed to produce a proof."""
