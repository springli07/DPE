"""Support coverage for supplied rules."""


def coverage(bank, inputs):
    chosen, _ = bank.assign(inputs)
    return None if not len(chosen) else float((chosen >= 0).mean())
