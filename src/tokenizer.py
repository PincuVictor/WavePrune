import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from .download_data import SOURCES, lines


def training_text(limit):
    for source in SOURCES:
        words = 0
        for line in lines("10M", source):
            yield line
            words += len(line.split())
            if limit and words >= limit // len(SOURCES):
                break


def dev_splits(tok, cfg):
    # Disjoint target ranges, each with its own first context token.
    size = cfg["eval_tokens"] // len(SOURCES) + 1
    eos = tok.token_to_id("<eos>")
    streams = []
    for source in SOURCES:
        ids = []
        for line in lines("dev", source):
            ids.extend(tok.encode(line).ids + [eos])
            if len(ids) >= 2 * size:
                break
        if len(ids) < 2 * size:
            raise ValueError(f"Insufficient development data for {source}")
        streams.append(ids[:2 * size])
    return torch.tensor(streams).split(size, dim=1)


def prepare_tokens(cfg, out):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=cfg["vocab_size"], special_tokens=["<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(training_text(cfg["max_tokens"]), trainer)
    tok.save(str(out / "tokenizer.json"))
    cfg["vocab_size"] = tok.get_vocab_size()
    eos = tok.token_to_id("<eos>")
    quota = cfg["max_tokens"] // len(SOURCES)
    ids, records, starts = [], [], []
    for source in SOURCES:
        begin = len(ids)
        for line in lines("10M", source):
            encoded = tok.encode(line).ids + [eos]
            if cfg["max_tokens"] and len(ids) - begin + len(encoded) > quota:
                break
            ids.extend(encoded)
            records.append((source, line, len(encoded)))
        # Every sampled window includes its final next-token label.
        stop = len(ids) - cfg["train_seq_len"]
        if stop <= begin:
            raise ValueError(f"Increase --max_tokens to fit one sequence for {source}")
        starts.append(torch.arange(begin, stop))
    dev, held = dev_splits(tok, cfg)
    return torch.tensor(ids), torch.cat(starts), dev, held, records, tok
