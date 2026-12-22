"""Active images, preserving the stable indices of the source inventory."""

EXCLUDED_INPUTS = {
    "0dd0bc6df51eec11c00243dd850832e468ff44846b8aa1252eebba10b8de3a7e": "Дубликат длинного чека №21",
    "338ac90fa8fe191d361a4b9fc3d7e557cee7bdcbefd9c707e15c3e56ea209708": "Пустой кадр",
    "fba31042a7e90e0b84b0caa5cbe64e2015824dd91ef4be8ec5ac90b4e6c65f49": "Вырезка отдельной ячейки",
    "0665251d62ea7a6e783996965b052b88dffd532bb97a541ec61c4d80d1e73209": "Вырезка отдельной ячейки",
    "3f1da7cfdbaf4cdd079b64c2c94fce9360b286be844ae40dd9ce90474b5a6847": "Вырезка отдельной ячейки",
}


def active_cases(inventory):
    return [(index, source) for index, source in enumerate(inventory)
            if source["sha256"] not in EXCLUDED_INPUTS]
