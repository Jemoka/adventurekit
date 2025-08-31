# common standard library utilities
import os
import sys
import time
import json
import math
import random
from random import Random

from pathlib import Path
from argparse import Namespace
from contextlib import contextmanager

# machine learning and data utilities
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from torch.optim import AdamW
from torch.optim.lr_scheduler import SequentialLR, LinearLR

# huggingface
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers import get_cosine_schedule_with_warmup

# MLOps
import wandb

# logging
from loguru import logger

# our stuff
from model import *
from data import *
from utils import plot_logger

R = Random(7)


class Trainer:
    def main_process(self):
        if not self.distributed:
            return True
        else:
            return (
                torch.distributed.get_rank() == 0
                and int(os.environ.get("LOCAL_RANK", -1)) == 0
            )

    def world_size(self):
        if self.distributed:
            return dist.get_world_size()
        else:
            return 1

    def __init__(self, args, run_id=None):
        # set up the trainer
        self.args = args

        # Flag to check if we are running in a distributed environment
        self.distributed = False
        self.accumulate_steps = args.accumulate_steps
        self.per_device_batch_size = args.batch_size

        # scale down effective batch size to accumulate size per device
        if os.environ.get("LOCAL_RANK"):
            dist.init_process_group("nccl")
            self.distributed = True

            assert self.per_device_batch_size % dist.get_world_size() == 0, (
                "Effective batch size must be divisible by number of processes"
            )
            self.per_device_batch_size //= dist.get_world_size()
        assert self.per_device_batch_size % self.accumulate_steps == 0, (
            "Effective batch size must be divisible by effective accumulate steps"
        )
        self.per_device_batch_size //= self.accumulate_steps

        # scale *up* the total steps as a function of how many steps to accumulate
        self.total_batches = args.total_steps * self.accumulate_steps

        # initialize wandb
        if self.main_process():
            wandb.init(
                project="fork",
                config=vars(args),
                mode=None if args.wandb else "disabled",
                name=args.experiment,
                resume="allow",
                id=run_id,
            )

        # set up logger that's noop on main process
        def log(*args, **kwargs):
            if self.main_process():
                wandb.log(*args, **kwargs)

        self.plot, self.get_plots = plot_logger(logger=log, args=self.args)

        # ...and the output path
        save_dir = Path(args.out_dir) / args.experiment
        save_dir.mkdir(parents=True, exist_ok=True)

        self.save_dir = save_dir / "checkpoint"
        self.best_dir = str(save_dir / "best")

        self.model = GPT(args)

        self.optim = self.model.configure_optimizers(
            weight_decay=args.weight_decay,
            learning_rate=args.lr,
            betas=(args.beta1, args.beta2),
            device_type="cuda" if torch.cuda.is_available() else "cpu",
        )

        if self.distributed:
            # could switch to FSDP, as needed
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model.to(self.device)
            )
        else:
            self.model = self.model.to(self.device)

        # optimizer
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optim,
            int((self.total_batches * self.args.warmup_pct)),
            int(self.total_batches),
        )

        # compute training size + the counter (useful for mid-checkpoint recovery)
        self.global_step_counter_ = 0
        self.best_val_score_ = float("-inf")  # "score" means higher is better

        # weeeeeeeeeeee
        if self.main_process():
            wandb.watch(self.model)

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS"""
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        if self.distributed:
            N = self.model.module.get_num_params()
        else:
            N = self.model.get_num_params()
        cfg = self.args
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0 / dt)  # per second
        flops_promised = self.args.flops_promised * self.world_size()
        mfu = flops_achieved / flops_promised
        return mfu

    def _vomit(self):
        """recursively vomit every method and attribute of self into a namespace

        only useful if you are Jack and has a weird Jupyter setup. I apologise
        for the this abuse of all that's good about Python.
        """

        from types import SimpleNamespace

        ns = SimpleNamespace()

        from torch.nn import ModuleList

        buffer = [(i, self) for i in dir(self) if i[0] != "_"]
        names = []
        while len(buffer) > 0:
            member, head = buffer.pop(-1)
            attr = getattr(head, member)
            ns.__dict__[member] = attr

            def include(attr):
                for j in dir(attr):
                    if j not in names and j[0] != "_":
                        buffer.append((j, attr))
                        names.append(j)

            # some special rules for including things
            if isinstance(attr, ModuleList):
                for component in attr:
                    include(component)
            else:
                include(attr)

        return ns

    def train(self):
        self.epoch()
        self.finish()

    def finish(self):
        pass  # noop

    def val(self):
        self.model.eval()
        losses = []
        scores = []
        count = 0
        for i in range(
            0, vars(self.args).get("validation_steps", 256), self.per_device_batch_size
        ):
            with torch.inference_mode():
                # get a batch and inference
                x, y = self.batch("val", deterministic_key=i)
                output, loss = self.model(x, y)

                # for pretraining, loss is just the inverse of the loss
                losses.append(loss.cpu().item())
                scores.append(((1 / loss) * x.size(0)).item())

            count += x.size(0)

        loss = sum(losses) / len(losses)
        score = sum(scores) / count
        metrics = {"val/loss": loss, "val/score": score}
        self.model.train()

        return score, metrics

    def batch(self, slice="train", deterministic_key=None):
        x, y = get_batch(
            self.args,
            self.per_device_batch_size,
            slice,
            self.device,
            deterministic_key=deterministic_key,
        )
        return x.long(), y.long()

    def epoch(self):
        if self.main_process():
            logger.info("BEGIN EPOCH")

        mfu_measurement_step_counter = 0
        mfu_start = time.time()

        # because sometimes the load function may skip some epochs
        for indx in range(self.global_step_counter_, self.total_batches + 1):
            i = self.batch()

            # take a step, optionally with plotting
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                if (self.global_step_counter_ % self.accumulate_steps == 0) and (
                    self.global_step_counter_ // self.accumulate_steps
                ) % self.args.plot_interval == 0:
                    with self.plot(
                        self.global_step_counter_ // self.accumulate_steps,
                        debug=(not self.args.wandb),
                    ):
                        loss, train_metrics = self.step(i, indx)
                else:
                    loss, train_metrics = self.step(i, indx)
            train_metrics["train/lr"] = self.optim.param_groups[0]["lr"]
            mfu_measurement_step_counter += 1

            # perform logging, and then increment
            # (we do this because global_step_counter_
            #  is useful not as the # of steps but how
            #  many we need to skip for warm start)
            if (
                (self.global_step_counter_ % self.accumulate_steps == 0)
                and (self.global_step_counter_ // self.accumulate_steps == 0)
                % self.args.report_interval
                == 0
                and indx != 0
            ):
                if mfu_measurement_step_counter > 0:
                    mfu = self.estimate_mfu(
                        mfu_measurement_step_counter
                        * self.per_device_batch_size
                        * self.world_size(),
                        time.time() - mfu_start,
                    )
                    mfu_start = time.time()
                    mfu_measurement_step_counter = 0
                    train_metrics["train/mfu"] = mfu

                if self.main_process():
                    wandb.log(
                        train_metrics,
                        step=self.global_step_counter_ // self.accumulate_steps,
                    )
                    logger.info(
                        "TRAIN | {}/{} | loss {}",
                        self.global_step_counter_ // self.accumulate_steps,
                        self.total_batches // self.accumulate_steps,
                        loss,
                    )
            self.global_step_counter_ += 1

            logger.debug("STEP | {} | {}", indx, train_metrics)

            # save a checkpoint, if needed
            if (
                (self.global_step_counter_ // self.accumulate_steps)
                % self.args.checkpoint_interval
                == 0
                and indx != 0
                and self.global_step_counter_ % self.accumulate_steps == 0
            ):
                self.save(str(self.save_dir))
            # perform validation and save a checkpoint, if needed
            if (
                (self.global_step_counter_ // self.accumulate_steps)
                % self.args.validation_interval
                == 0
                and indx != 0
                and self.global_step_counter_ % self.accumulate_steps == 0
            ):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    score, val_metrics = self.val()
                if self.main_process():
                    wandb.log(
                        val_metrics,
                        step=self.global_step_counter_ // self.accumulate_steps,
                    )
                    logger.info(
                        "VAL | {} | score {}",
                        self.global_step_counter_ // self.accumulate_steps,
                        score,
                    )

                if score > self.best_val_score_:
                    if self.main_process():
                        logger.info("VAL | BEST SCORE | score {}", score)
                    self.best_val_score_ = score
                    self.save(self.best_dir)

    def gradients(self, batch):
        x, y = batch

        _, loss = self.model(x, y)

        (loss / self.accumulate_steps).backward()
        loss = loss.cpu().item()
        metrics = {"train/loss": loss}

        return loss, metrics

    def step(self, batch, indx):
        if indx % self.accumulate_steps == 0:
            loss, metrics = self.gradients(batch)
            self.optim.step()
            self.scheduler.step()
            self.optim.zero_grad()
        else:
            if self.distributed:
                with self.model.no_sync():
                    loss, metrics = self.gradients(batch)
            else:
                loss, metrics = self.gradients(batch)

        return loss, metrics

    def load(self, path):
        logger.debug("CHECKPOINT | loading checkpoint from {}", path)

        if self.distributed:
            dist.barrier()

        state = torch.load(os.path.join(path, "rng.pt"))
        random.setstate(state["python_random"])
        np.random.set_state(state["numpy_random"])
        torch.set_rng_state(state["torch_random"])
        if torch.cuda.is_available() and state["torch_cuda_random"] is not None:
            torch.cuda.set_rng_state_all(state["torch_cuda_random"])

        self.model.load_state_dict(
            torch.load(os.path.join(path, "model.pt"), map_location=self.device)
        )
        self.optim.load_state_dict(
            torch.load(os.path.join(path, "optim.pt"), map_location=self.device)
        )
        if self.scheduler is not None:
            self.scheduler.load_state_dict(
                torch.load(os.path.join(path, "scheduler.pt"), map_location=self.device)
            )

        with open(os.path.join(path, "config.json"), "r") as df:
            data = json.load(df)

        self.args = Namespace(**data.get("config", {}))
        self.global_step_counter_ = data.get("steps", 0)
        self.best_val_score_ = data.get("score", 0)

    def save(self, path):
        logger.debug("CHECKPOINT | saving checkpoint at {}", path)

        os.makedirs(path, exist_ok=True)

        if self.distributed:
            dist.barrier()
        if self.main_process():
            torch.save(self.model.state_dict(), os.path.join(path, "model.pt"))
            torch.save(self.optim.state_dict(), os.path.join(path, "optim.pt"))
            if self.scheduler is not None:
                torch.save(
                    self.scheduler.state_dict(), os.path.join(path, "scheduler.pt")
                )
            torch.save(
                {
                    "python_random": random.getstate(),
                    "numpy_random": np.random.get_state(),
                    "torch_random": torch.get_rng_state(),
                    "torch_cuda_random": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                },
                os.path.join(path, "rng.pt"),
            )

        with open(os.path.join(path, "config.json"), "w") as df:
            json.dump(
                {
                    "config": vars(self.args),
                    "steps": self.global_step_counter_,
                    "score": self.best_val_score_,
                    "wandb": wandb.run.id if self.args.wandb else None,
                },
                df,
            )

    @classmethod
    def from_pretrained(cls, path, disable_wandb=True):
        with open(os.path.join(path, "config.json"), "r") as df:
            data = json.load(df)
        args = Namespace(**data.get("config", {}))
        args.wandb = False if disable_wandb else args.wandb
        new = cls(args, run_id=data.get("wandb"))
        new.load(path)

        if disable_wandb:
            new.args.wandb = False

        return new

    @property
    def device(self):
        local_rank = 0 if not self.distributed else int(os.environ["LOCAL_RANK"])
        return (
            torch.device(f"cuda:{local_rank}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
