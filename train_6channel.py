import argparse
import logging
import math
import os
from datetime import datetime

import torch
from models import get_model
from my_datasets import get_dataloader
from losses import CombinedMarginLoss
from lr_scheduler import PolynomialLRWarmup
from partial_fc_v2 import PartialFC_V2
from torch import distributed
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.utils_callbacks import CallBackLogging
from configs import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import AverageMeter, init_logging
from utils.security import load_checkpoint, load_model_state_dict, sanitize_experiment_config
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook

assert torch.__version__ >= "1.12.0", "In order to enjoy the features of the new torch, \
we have upgraded the torch to 1.12.0. torch before than 1.12.0 may not work in the future."

try:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    distributed.init_process_group("nccl")
except KeyError:
    rank = 0
    local_rank = 0
    world_size = 1
    distributed.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:12584",
        rank=rank,
        world_size=world_size,
    )

def print_once(*args, **kwargs):
    if local_rank == 0:
        print(*args, **kwargs)

def main(args):

    # get config
    cfg = get_config(args.config)
    # global control random seed
    setup_seed(seed=cfg.seed, cuda_deterministic=False)
    gradient_acc = int(cfg.gradient_acc)
    if gradient_acc < 1:
        raise ValueError("gradient_acc must be at least 1.")

    torch.cuda.set_device(local_rank)

    if args.save_to:
        output_dir = args.save_to
    else:
        output_dir = cfg.output+'/'+args.config
    os.makedirs(output_dir, exist_ok=True)
    init_logging(rank, output_dir)
    logging.info(f"use config: {args.config}")
    logging.info(f"world size: {world_size} rank: {rank} local rank: {local_rank}")

    summary_writer = (
        SummaryWriter(log_dir=os.path.join(output_dir, "tensorboard"))
        if rank == 0
        else None
    )
    
    wandb_logger = None
    if cfg.using_wandb:
        import wandb
        try:
            wandb.login()
        except Exception as error:
            raise RuntimeError(
                "W&B authentication failed. Configure WANDB_API_KEY in the environment "
                "or use the W&B CLI login flow."
            ) from error

        run_name = datetime.now().strftime("%y%m%d_%H%M") + f"_GPU{rank}"
        run_name = run_name if cfg.suffix_run_name is None else run_name + f"_{cfg.suffix_run_name}"
        try:
            wandb_logger = wandb.init(
                entity = cfg.wandb_entity, 
                project = cfg.wandb_project, 
                sync_tensorboard = True,
                resume=cfg.wandb_resume,
                name = run_name, 
                notes = cfg.notes) if rank == 0 or cfg.wandb_log_all else None
            if wandb_logger:
                wandb_logger.config.update(sanitize_experiment_config(cfg))
        except Exception as error:
            raise RuntimeError(
                "W&B initialization failed. Verify the configured entity, project, and access."
            ) from error

    print_once(f'create model: {cfg.model}')
    backbone = get_model(cfg.model).cuda()

    if cfg.pretrain:
        print_once("init model from a trusted local checkpoint")
        state_dict = load_model_state_dict(cfg.pretrain)
        msg = backbone.load_state_dict(state_dict, strict=True)

        print(msg)

    backbone = torch.nn.parallel.DistributedDataParallel(
        module=backbone, broadcast_buffers=False, device_ids=[local_rank], bucket_cap_mb=16,
        find_unused_parameters=True)
    backbone.register_comm_hook(None, fp16_compress_hook)
    backbone.train()
    # FIXME using gradient checkpoint if there are some unused parameters will cause error
    backbone._set_static_graph()

    print_once(f'init dataloader, use dataset: {cfg.dataset}')
    train_loader = get_dataloader(
        cfg.dataset,
        cfg.train_file,
        cfg.image_root,
        local_rank,
        cfg.batch_size,
        cfg.seed,
        cfg.num_workers
    )

    print_once('init loss')
    margin_loss = CombinedMarginLoss(
        64,
        cfg.margin_list[0],
        cfg.margin_list[1],
        cfg.margin_list[2],
        cfg.interclass_filtering_threshold
    )

    print_once('init optimizer')
    if cfg.optimizer == "sgd":
        module_partial_fc = PartialFC_V2(
            margin_loss, cfg.embedding_size, cfg.num_classes,
            cfg.sample_rate, False)
        module_partial_fc.train().cuda()
        # TODO the params of partial fc must be last in the params list
        opt = torch.optim.SGD(
            params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
            lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)

    elif cfg.optimizer == "adamw":
        module_partial_fc = PartialFC_V2(
            margin_loss, cfg.embedding_size, cfg.num_classes,
            cfg.sample_rate, False)
        module_partial_fc.train().cuda()
        opt = torch.optim.AdamW(
            params=[{"params": backbone.parameters()}, {"params": module_partial_fc.parameters()}],
            lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")

    micro_batches_per_epoch = len(train_loader)
    if micro_batches_per_epoch == 0:
        raise ValueError(
            "Training CSV does not contain enough samples for one batch. "
            "Reduce batch_size or add more samples."
        )
    optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / gradient_acc)
    warmup_step = int(optimizer_steps_per_epoch * cfg.warmup_epoch)
    total_step = optimizer_steps_per_epoch * cfg.num_epoch

    logging.info(f'batch size: {cfg.batch_size}')
    logging.info(f'gradient accumulation: {gradient_acc}')
    logging.info(f'micro batches in epoch: {micro_batches_per_epoch}')
    logging.info(f'optimizer steps in epoch: {optimizer_steps_per_epoch}')
    logging.info(f'warmup step: {warmup_step}')
    logging.info(f'total step: {total_step}')

    lr_scheduler = PolynomialLRWarmup(
        optimizer=opt,
        warmup_iters=warmup_step,
        total_iters=total_step)

    start_epoch = 0
    global_step = 0
    if cfg.resume:
        print("resume from a trusted local checkpoint")
        dict_checkpoint = load_checkpoint(
            os.path.join(cfg.resume_from, f"checkpoint_gpu_{rank}.pt")
        )
        start_epoch = dict_checkpoint["epoch"]
        global_step = dict_checkpoint["global_step"]
        backbone.module.load_state_dict(dict_checkpoint["state_dict_backbone"])
        module_partial_fc.load_state_dict(dict_checkpoint["state_dict_softmax_fc"])
        opt.load_state_dict(dict_checkpoint["state_optimizer"])
        lr_scheduler.load_state_dict(dict_checkpoint["state_lr_scheduler"])

        del dict_checkpoint

    # for key, value in cfg.items():
    #     num_space = 25 - len(key)
    #     logging.info(": " + key + " " * num_space + str(value))

    # callback_verification = CallBackVerification(
    #     val_targets=cfg.val_targets, rec_prefix=cfg.rec, 
    #     summary_writer=summary_writer, wandb_logger = wandb_logger
    # )
    callback_logging = CallBackLogging(
        epoch_size=optimizer_steps_per_epoch,
        frequent=cfg.frequent,
        total_step=total_step,
        batch_size=cfg.batch_size * gradient_acc,
        start_step = global_step,
        writer=summary_writer
    )

    loss_am = AverageMeter()
    amp = torch.cuda.amp.grad_scaler.GradScaler(growth_interval=100)

    for epoch in range(start_epoch, cfg.num_epoch):

        if isinstance(train_loader, DataLoader):
            train_loader.sampler.set_epoch(epoch)


        # image-text

        for in_epoch, (images, labels) in enumerate(train_loader):
            images = images.to('cuda')
            labels= labels.to('cuda')

            # image-text
            # img_embeddings, text_embeddings = backbone(images, texts)
            # loss_i = module_partial_fc(img_embeddings, labels)
            # loss_t = module_partial_fc(text_embeddings, labels)
            # loss = loss_i+loss_t

            # only-image
            local_embeddings = backbone(images)
            loss = module_partial_fc(local_embeddings, labels)

            accumulation_window_start = (in_epoch // gradient_acc) * gradient_acc
            accumulation_size = min(
                gradient_acc,
                micro_batches_per_epoch - accumulation_window_start,
            )
            loss_for_backward = loss / accumulation_size
            if cfg.fp16:
                amp.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            is_last_batch = in_epoch + 1 == len(train_loader)
            with torch.no_grad():
                loss_am.update(loss.item(), 1)

            if (in_epoch + 1) % gradient_acc != 0 and not is_last_batch:
                continue

            if cfg.fp16:
                amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), cfg.clip_grad_norm)
            if cfg.fp16:
                amp.step(opt)
                amp.update()
            else:
                opt.step()
            opt.zero_grad()
            lr_scheduler.step()
            global_step += 1

            with torch.no_grad():
                if wandb_logger:
                    wandb_logger.log({
                        'Loss/Step Loss': loss.item(),
                        'Loss/Train Loss': loss_am.avg,
                        'Process/Step': global_step,
                        'Process/Epoch': epoch
                    })
                optimizer_step_in_epoch = math.ceil((in_epoch + 1) / gradient_acc)
                callback_logging(
                    optimizer_step_in_epoch,
                    global_step,
                    loss_am,
                    epoch,
                    cfg.fp16,
                    lr_scheduler.get_last_lr()[0],
                    amp,
                )
        save_epoch_to = f'{output_dir}/epoch_{epoch + 1}'
        if cfg.save_all_states:
            checkpoint = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "state_dict_backbone": backbone.module.state_dict(),
                "state_dict_softmax_fc": module_partial_fc.state_dict(),
                "state_optimizer": opt.state_dict(),
                "state_lr_scheduler": lr_scheduler.state_dict()
            }

            # save the full training state locally so training can be resumed
            os.makedirs(save_epoch_to, exist_ok=True)
            torch.save(checkpoint, os.path.join(save_epoch_to, f"checkpoint_gpu_{rank}.pt"))

        if rank == 0:
            os.makedirs(save_epoch_to, exist_ok=True)
            path_module = os.path.join(save_epoch_to, "model.pt")
            torch.save(backbone.module.state_dict(), path_module)

            # print(f'start evaluate')
            # test_model = backbone.module.cuda()
            # test_model.half()
            # test_model.eval()

            # v1_result = eval(test_model, 'v1')
            # v2_result = eval(test_model, 'v2')
            # del test_model
            # v1_record = {}
            # v1_record['r1'] = float(v1_result[0])
            # v1_record['r4'] = float(v1_result[1])
            # v1_record['r8'] = float(v1_result[2])
            # v1_record['r20'] = float(v1_result[3])
            # v1_record['ap4'] = float(v1_result[4])
            # v1_record['ap8'] = float(v1_result[5])
            # v1_record['ap20'] = float(v1_result[6])

            # v2_record = {}
            # v2_record['s1'] = float(v2_result[0])
            # v2_record['s4'] = float(v2_result[1])
            # v2_record['s8'] = float(v2_result[2])
            # v2_record['s20'] = float(v2_result[3])
            # v2_record['nr4'] = float(v2_result[4])
            # v2_record['nr8'] = float(v2_result[5])
            # v2_record['nr20'] = float(v2_result[6])


            # writer.add_scalars('v1', v1_record, epoch+1)
            # writer.add_scalars('v2', v2_record, epoch+1)




if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    parser = argparse.ArgumentParser(
        description="Distributed Arcface Training in Pytorch")
    parser.add_argument("config", type=str, help="py config file")
    parser.add_argument('--save_to', type=str, default='')
    parser.add_argument('--tables', type=str, default='')
    main(parser.parse_args())
