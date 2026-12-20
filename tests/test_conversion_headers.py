"""tiktak §155: the conversion keeps the H.264 headers TikTok sends beside the video."""

import os
import stat

import pytest

from utils.video_management import VideoManagement


def _fake_ffmpeg(tmp_path, filter_does):
    """An ffmpeg that logs its arguments and writes its output file."""
    log, fake = tmp_path / "calls", tmp_path / "ffmpeg"
    fake.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{log}"\n'
        + {"works": "",
           "refuses": 'case "$*" in *h264_mp4toannexb*) echo "Codec not supported" >&2; exit 1;; esac\n',
           "drops": 'case "$*" in *h264_mp4toannexb*) '
                    'echo "Error applying bitstream filters to a packet" >&2;; esac\n',
           **{f"drops one, {what} cut": 'case "$*" in *h264_mp4toannexb*) echo "  Stream #0:1: Video: h264" >&2; '
                                        f'echo "corrupt input packet in stream {stream}" >&2; '
                                        'echo "Error applying bitstream filters to a packet" >&2;; esac\n'
              for what, stream in (("picture", 1), ("sound", 0))}}[filter_does]
        + 'for a in "$@"; do case "$a" in *_flv.mp4) ;; *.mp4) echo mp4 > "$a";; esac; done\n'
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return str(fake), log


@pytest.mark.parametrize("filter_does, calls", [("works", 1), ("refuses", 2), ("drops", 2), ("drops one, picture cut", 1), ("drops one, sound cut", 2)])
def test_the_headers_are_kept_and_no_picture_is_lost_for_them(tmp_path, filter_does, calls):
    raw = tmp_path / "TK_a_2026.12.19_11-46-16_flv.mp4"
    raw.write_bytes(b"FLV\x01")
    fake, log = _fake_ffmpeg(tmp_path, filter_does)

    VideoManagement.convert_flv_to_mp4(str(raw), ffmpeg_path=fake)

    made = log.read_text().splitlines()
    assert len(made) == calls
    assert "-bsf:v h264_mp4toannexb" in made[0] and "-xerror" not in made[0] and "-c copy" in made[0]
    assert all("h264_mp4toannexb" not in line for line in made[1:])
    assert (tmp_path / "TK_a_2026.12.19_11-46-16.mp4").exists()
    assert not os.path.exists(raw)


def test_a_capture_both_tries_refuse_is_kept(tmp_path):
    raw = tmp_path / "TK_a_2026.12.19_11-46-16_flv.mp4"
    raw.write_bytes(b"FLV\x01")
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)

    VideoManagement.convert_flv_to_mp4(str(raw), ffmpeg_path=str(fake))

    assert raw.exists()
