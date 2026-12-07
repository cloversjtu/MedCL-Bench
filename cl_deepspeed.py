import deepspeed
import argparse

def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    给外部 argparse 注入 DeepSpeed 相关参数。
    目前你只需要 local_rank，其他复杂配置我们都走 config dict。
    """
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="local rank passed from distributed launcher"
    )
    return parser


def initialize(
    model,
    model_parameters=None,
    config=None,
    optimizer=None,
    lr_scheduler=None,
    dist_init_required=None,
    **kwargs,
):
    return deepspeed.initialize(
        model=model,
        model_parameters=model_parameters,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        dist_init_required=dist_init_required,
        **kwargs,
    )