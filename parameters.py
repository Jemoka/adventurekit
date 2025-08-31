import argparse

parser = argparse.ArgumentParser(prog='fork')

# logistics
parser.add_argument("experiment", help="name for the experiment", type=str)
parser.add_argument('-v', '--verbose', action='count', default=0, help="log level")
parser.add_argument("--wandb", default=False, action="store_true", help="whether to use wandb")
parser.add_argument("--warm_start", default=None, type=str, help="recover trainer from this path")
parser.add_argument("--local-rank", "--local_rank", default=0, type=int, help="the local rank of this run")
parser.add_argument("--flops_promised", default=1671e12, type=float, help="how many flops does our hardware promise (for MFU measurements); default to H100")

# intervals
parser.add_argument("--report_interval", default=64, type=int, help="save to wandb every this many steps")
parser.add_argument("--plot_interval", default=256, type=int, help="checkpoint every this many steps")
parser.add_argument("--checkpoint_interval", default=256, type=int, help="checkpoint every this many steps")
parser.add_argument("--validation_interval", default=256, type=int, help="validate every this many steps")

# dataset
parser.add_argument("--data_dir", help="where is the data dumped (should have the tokens memmapped by train.bin/val.bin under)?", type=str, default="./data/openwebtext")
parser.add_argument("--out_dir", help="directory to save checkpoints and outputs", type=str, default="output")

# scaling
parser.add_argument("--total_steps", help="effective gradient step count", type=int, default=819_200)
parser.add_argument("--batch_size", help="effective batch size", type=int, default=128)
parser.add_argument("--accumulate_steps", help="batch size", type=int, default=16)
parser.add_argument("--validation_steps", help="number of steps to validate, *per device*", type=int, default=128)

# hyperparameters
parser.add_argument("--lr", help="learning rate", type=float, default=2.5e-4)
parser.add_argument("--warmup_pct", help="percentage of steps to warmup", type=float, default=0.01)

## optimizer configuration
parser.add_argument("--weight_decay", type=float, default=1e-1, help="AdamW weight decay")
parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1 parameter") 
parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2 parameter")

# GPT model construction arguments
parser.add_argument("--block_size", help="context length", type=int, default=1024)
parser.add_argument("--vocab_size", help="vocabulary size", type=int, default=50304)
parser.add_argument("--n_layer", help="number of layers", type=int, default=12)
parser.add_argument("--n_head", help="number of attention heads", type=int, default=12)
parser.add_argument("--n_embd", help="embedding size", type=int, default=768)
parser.add_argument("--dropout", help="dropout rate", type=float, default=0.0)
parser.add_argument("--no_bias", help="do not use bias in linear layers", dest="bias", action="store_false", default=True)

