import os
import re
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
                """What ffmpeg said on stderr."""
                return ffmpeg.input(file).output(output_file, **output_args, **more).run(
                    quiet=True, cmd=ffmpeg_path or "ffmpeg"
                )[1]

            if bitrate:
                convert()
            else:
                # tiktak §155: when the picture changes size, TikTok sends the
                # new H.264 header in an FLV tag of its own, and a plain copy
                # drops it: the player shows no picture from there on. This
                # filter puts the newest header in front of every keyframe that
                # has none. Here or never: the FLV is deleted below. It refuses
                # any other codec, so the plain copy is still tried.
                # 🚨 The filter DROPS a damaged picture and ffmpeg still exits
                # 0: then too the plain copy, which keeps every packet. Not
                # -xerror: it also stops at a capture cut mid-tag. The PICTURE
                # the file ends inside is dropped too ("corrupt input packet"),
                # and is no loss: half a picture, against every header. Only
                # that one: a file that ends inside sound says it as well.
                try:
                    said = convert(**{
                        "bsf:v": "h264_mp4toannexb", "loglevel": "repeat+info",
                    }) or b""
                    video = re.search(rb"Stream #0:(\d+)[^\n]*: Video:", said)
                    cut = video and re.search(
                        rb"corrupt input packet in stream " + video[1] + rb"\b", said
                    )
                    kept = said.count(b"Error applying bitstream filters") <= (
                        1 if cut else 0
                    )
                except ffmpeg.Error as e:
                    said, kept = e.stderr or b"", False
                if not kept:
                    logger.warning(
                        f"Converting {file} without its H.264 headers: "
                        f"{said.decode(errors='replace').strip()[-200:]}"
                    )
                    convert()

        except ffmpeg.Error as e:
            logger.error(
                f"ffmpeg conversion failed: {e.stderr.decode() if hasattr(e, 'stderr') else str(e)}"
            )
            return

        try:
            os.remove(file)
        except FileNotFoundError:
            # tiktak's ingest took a silent capture while ffmpeg read it. Not a
            # crash, but both may have written the same .mp4, so leave a trace.
            logger.warning(
                f"{file} was already taken when its conversion ended — if ingest "
                f"converted it at the same time, check {Path(output_file).name}."
            )
        logger.info(f"Finished converting {Path(output_file).resolve()}\n")
