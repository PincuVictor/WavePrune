import csv
import math
import time

import torch
from .model import Decoder
from .evaluate import loss, validate, evaluate


def train(mode, cfg, data, starts, dev, held, out):
    seed, steps = cfg["seed"], cfg["max_steps"]
    batch, length = cfg["batch_size"], cfg["train_seq_len"]
    torch.manual_seed(seed)
    model = Decoder(cfg, mode).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    # Independent sampler and reset dropout RNG after position initialization.
    sampler = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    offsets = torch.arange(length + 1, device=data.device)
    path = out / "checkpoints" / f"{mode}.pt"
    best = math.inf
    start = then = time.perf_counter()
    count = 0
    running = 0
    with open(out / "logs" / f"{mode}.csv", "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["step", "train_loss", "val_loss", "val_ppl",
                      "tokens_per_sec", "elapsed_sec"])
        for step in range(1, steps+1):
            indices = torch.randint(len(starts), (batch, 1), generator=sampler)
            tokens = data[starts[indices].to(data.device) + offsets]
            opt.zero_grad(set_to_none=True)
            value = loss(model, tokens[:, :-1], tokens[:, 1:])
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            running += value.detach()
            count += 1
            if step % cfg["eval_interval"] and step != steps:
                continue
            avg = running.item() / count
            rate = count * batch * length / (time.perf_counter() - then)
            val = validate(model, dev, length, batch)["loss"]
            print(mode, step, "selection PPL", round(math.exp(val), 2), flush=True)
            if not math.isfinite(val + avg):
                raise ArithmeticError(f"Nonfinite loss for {mode} at step {step}")
            log.writerow([step, avg, val, math.exp(val), rate, time.perf_counter()-start])
            file.flush()
            if val < best:
                best = val
                torch.save(dict(model=model.state_dict(), step=step, config=cfg,
                                mode=mode), path)
            model.train()
            running = count = 0
            then = time.perf_counter()
    checkpoint = torch.load(path, weights_only=True, map_location=data.device)
    model.load_state_dict(checkpoint["model"])
    row = evaluate(model, mode, held, cfg)
    row["selection_loss"] = best
    row["step"] = checkpoint["step"]
    print(mode, "best step", row["step"], "PPL", round(row["val_ppl"], 2), flush=True)
    return row
