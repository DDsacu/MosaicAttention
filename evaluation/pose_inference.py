from __future__ import annotations


def infer_w2c(runner, images):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    predictions, stats = runner.infer(images)
    pose_encoding = predictions["pose_enc"]
    with runner.torch.autocast(device_type=runner.device.type, enabled=False):
        extrinsic, _ = pose_encoding_to_extri_intri(pose_encoding.float(), images.shape[-2:])
    return extrinsic[0].detach().cpu().numpy(), stats


def configure_camera_only(runner):
    runner.model.depth_head = None
    runner.model.point_head = None
    runner.model.track_head = None
    return runner
