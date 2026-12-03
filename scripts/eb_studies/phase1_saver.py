"""Mid-epoch Phase-1 checkpoints for ``train_hllhc_e2e`` (EB studies, Dec 2026).

Production Phase 1 saves only at the end of the epoch (about 9 h for s8).
``install(T, every, folder, runname)`` wraps ``T.train_phase1_epoch`` so that
model and optimiser are also saved every ``every`` batches. Training itself
is unchanged: the wrapper only observes the batches the loader yields.
"""

from __future__ import annotations

from pathlib import Path

from pv_finder.utils.utilities import save_checkpoint


class _SavingLoader:
    def __init__(
        self, loader, model, optimizer, every: int, folder: Path, runname: str
    ):
        self.loader, self.model, self.opt = loader, model, optimizer
        self.every, self.folder, self.runname = every, folder, runname

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        for k, batch in enumerate(self.loader):
            if k > 0 and k % self.every == 0:
                p = self.folder / f"{self.runname}_phase1_step_{k}_fullstate.pth"
                save_checkpoint(self.model, self.opt, 0, float("nan"), path=str(p))
                self.model.train()
                print(f"  saved {p.name}", flush=True)
            yield batch


def install(T, every: int, folder: str, runname: str) -> None:
    orig = T.train_phase1_epoch

    def wrapped(model, loader, optimizer, *args, **kw):
        sl = _SavingLoader(loader, model, optimizer, every, Path(folder), runname)
        return orig(model, sl, optimizer, *args, **kw)

    T.train_phase1_epoch = wrapped
