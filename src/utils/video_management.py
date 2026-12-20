import os
import time
from pathlib import Path

import ffmpeg

from utils.logger_manager import logger


class VideoManagement:
    @staticmethod
    def wait_for_file_release(file, timeout=10):
        """
        Wait until the file is released (not locked anymore) or timeout is reached.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                with open(file, "ab"):
                    return True
            except PermissionError:
                time.sleep(0.5)
        return False

    @staticmethod
    def convert_flv_to_mp4(file, bitrate=None, ffmpeg_path=None):
        """
        Convert the video from flv format to mp4 format
        """
        # 🚨 §104: wait_for_file_release() opens with mode "ab", which CREATES a
        # missing file. After tiktak's ingest adopted a capture mid-recording that
        # made a 0-byte stub here, and ffmpeg then failed with "moov atom not found".
        if not os.path.exists(file):
            logger.warning(f"{file} no longer exists — nothing to convert.")
            return

        logger.info("Converting {} to MP4 format...".format(file))

        if not VideoManagement.wait_for_file_release(file):
            logger.error(
                f"File {file} is still locked after waiting. Skipping conversion."
            )
            return

        try:
            output_args = {
                "c": "copy",
                "y": "-y",
            }
            output_file = file.replace("_flv.mp4", ".mp4")

            if bitrate:
                output_args["b:v"] = bitrate
                del output_args["c"]
                output_args["c:v"] = "libx264"
                output_args["c:a"] = "copy"

            def convert(**more):
                ffmpeg.input(file).output(output_file, **output_args, **more).run(
                    quiet=True, cmd=ffmpeg_path or "ffmpeg"
                )

            if bitrate:
                convert()
            else:
                # tiktak §155: when the picture changes size, TikTok sends the
                # new H.264 header in an FLV tag of its own, and a plain copy
                # drops it: the player shows no picture from there on. This
                # filter puts the newest header in front of every keyframe that
                # has none. Here or never: the FLV is deleted below. It refuses
                # any other codec, so the plain copy is still tried.
                # 🚨 xerror: without it the filter DROPS a damaged picture and
                # ffmpeg still exits 0. With it the plain copy takes over,
                # which keeps every packet.
                try:
                    convert(**{"bsf:v": "h264_mp4toannexb", "xerror": None})
                except ffmpeg.Error as e:
                    logger.warning(
                        f"Converting {file} without its H.264 headers: "
                        f"{(e.stderr or b'').decode(errors='replace').strip()[-200:]}"
                    )
                    convert()

        except ffmpeg.Error as e:
            logger.error(
                f"ffmpeg conversion failed: {e.stderr.decode() if hasattr(e, 'stderr') else str(e)}"
            )
            return

        os.remove(file)
        logger.info(f"Finished converting {Path(output_file).resolve()}\n")
