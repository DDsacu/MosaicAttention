from __future__ import annotations


def infer_w2c(runner, images):
    predictions, stats = runner.infer(images)
    if runner.config.model_family == "pi3":
        c2w = predictions["camera_poses"].float()
        return runner.torch.linalg.inv(c2w)[0].detach().cpu().numpy(), stats
    if runner.config.model_family == "da3":
        return predictions["extrinsics"][0].detach().float().cpu().numpy(), stats
    pose_encoding = predictions["pose_enc"]
    with runner.torch.autocast(device_type=runner.device.type, enabled=False):
        if runner.config.model_family == "omega":
            from vggt_omega.utils.pose_enc import encoding_to_camera

            extrinsic, _ = encoding_to_camera(pose_encoding.float(), images.shape[-2:])
        else:
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            extrinsic, _ = pose_encoding_to_extri_intri(pose_encoding.float(), images.shape[-2:])
    return extrinsic[0].detach().cpu().numpy(), stats


def configure_camera_only(runner):
    if runner.config.model_family in ("pi3", "da3"):
        return runner
    if runner.config.model_family == "omega":
        runner.model.dense_head = None
        runner.model.text_alignment_head = None
    else:
        runner.model.depth_head = None
        runner.model.point_head = None
        runner.model.track_head = None
    return runner
