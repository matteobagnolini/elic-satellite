import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import AverageMeter


def train_one_epoch(
    model, criterion, train_dataloader, optimizer, aux_optimizer, epoch, clip_max_norm, logger_train, tb_logger, current_step
):
    model.train()
    device = next(model.parameters()).device

    loss_meter = AverageMeter()
    bpp_meter = AverageMeter()
    mse_meter = AverageMeter()
    ms_ssim_meter = AverageMeter()
    aux_meter = AverageMeter()

    for i, d in enumerate(train_dataloader):
        d = d.squeeze(1)                # Remove dimension 1 (empty)
        d = d.to(device)
        batch_size = d.size(0)
        
        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        out_net = model(d)

        out_criterion = criterion(out_net, d)
        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        
        loss_meter.update(out_criterion["loss"].item(), batch_size)
        bpp_meter.update(out_criterion["bpp_loss"].item(), batch_size)
        aux_meter.update(aux_loss.item(), batch_size)
        
        if out_criterion.get("mse_loss") is not None:
            mse_meter.update(out_criterion["mse_loss"].item(), batch_size)
        if out_criterion.get("ms_ssim_loss") is not None:
            ms_ssim_meter.update(out_criterion["ms_ssim_loss"].item(), batch_size)

        current_step += 1

        if i % 10 == 0:
            if out_criterion["ms_ssim_loss"] is None:
                logger_train.info(
                    f"Train epoch {epoch}: ["
                    f"{i*len(d):5d}/{len(train_dataloader.dataset)}"
                    f" ({100. * i / len(train_dataloader):.0f}%)] "
                    f'Loss: {out_criterion["loss"].item():.4f} | '
                    f'MSE loss: {out_criterion["mse_loss"].item():.4f} | '
                    f'Bpp loss: {out_criterion["bpp_loss"].item():.2f} | '
                    f"Aux loss: {aux_loss.item():.2f}"
                )
            else:
                logger_train.info(
                    f"Train epoch {epoch}: ["
                    f"{i*len(d):5d}/{len(train_dataloader.dataset)}"
                    f" ({100. * i / len(train_dataloader):.0f}%)] "
                    f'Loss: {out_criterion["loss"].item():.4f} | '
                    f'MS-SSIM loss: {out_criterion["ms_ssim_loss"].item():.4f} | '
                    f'Bpp loss: {out_criterion["bpp_loss"].item():.2f} | '
                    f"Aux loss: {aux_loss.item():.2f}"
                )

    tb_logger.add_scalar('{}'.format('[train]: loss'), loss_meter.avg, epoch + 1)
    tb_logger.add_scalar('{}'.format('[train]: bpp_loss'), bpp_meter.avg, epoch + 1)
    tb_logger.add_scalar('{}'.format('[train]: aux_loss'), aux_meter.avg, epoch + 1)
    if out_criterion["mse_loss"] is not None:
        tb_logger.add_scalar('{}'.format('[train]: mse_loss'), mse_meter.avg, epoch + 1)
    if out_criterion["ms_ssim_loss"] is not None:
        tb_logger.add_scalar('{}'.format('[train]: ms_ssim_loss'), ms_ssim_meter.avg, epoch + 1)

    return current_step

