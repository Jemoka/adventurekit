"""
scratchpad.py
A place to test code snippets and experiment with new ideas.
"""

import sys
from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    format="<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan> |"
    "<level>{level: ^8}</level>| "
    "<magenta>({name}:{line})</magenta> <level>{message}</level>",
    level="DEBUG",
    colorize=True,
    enqueue=True,
    filter=lambda x: x["extra"].get("task", "") != "plot",
)

from trainer import Trainer
from commands import configure

args = configure("test", flops_promised=210e12, accumulate_steps=4)
trainer = Trainer(args)
trainer.train()

#! git  fetch && git checkout
# fa3dbb16dc795703c9e421ea9ee603fa35d57e27
# a422641e28abb323fca64275a6ba38207765c893
# 4fd75088b1d6009f3c3ab96dc5aaf01ea935760c
# 5710c9a7cc8a35cda3040dd64e2f003c3fbc8a18
# ! nvidia-smi
