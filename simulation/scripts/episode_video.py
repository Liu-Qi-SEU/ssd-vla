"""Record and verify the head camera, including on offline hosts."""
import shutil
import subprocess


class EpisodeVideo:
    def __init__(self, path, size=(320, 240)):
        self.path = str(path)
        self.frames = 0
        self.ffmpeg = shutil.which('ffmpeg')
        if self.ffmpeg:
            codecs = subprocess.run([self.ffmpeg, '-v', 'error', '-encoders'],
                                    capture_output=True, check=False)
            if b'libx264 ' not in codecs.stdout:
                self.ffmpeg = None
        if self.ffmpeg:
            self.process = subprocess.Popen([
                self.ffmpeg, '-nostdin', '-y', '-loglevel', 'error', '-f', 'rawvideo',
                '-pix_fmt', 'rgb24', '-s', f'{size[0]}x{size[1]}', '-r', '5', '-i', '-', '-c:v',
                'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                self.path], stdin=subprocess.PIPE)
        else:
            import cv2
            print('未找到带 libx264 的 FFmpeg，使用 OpenCV 录制 MPEG-4 视频。', flush=True)
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), 5, size)
            if not self.writer.isOpened():
                raise RuntimeError(f'无法录制视频：{self.path}')

    def write(self, rgb):
        if self.ffmpeg:
            self.process.stdin.write(rgb.tobytes())
        else:
            self.writer.write(rgb[:, :, ::-1])
        self.frames += 1

    def close(self):
        if self.ffmpeg:
            self.process.stdin.close()
            if self.process.wait():
                raise RuntimeError('FFmpeg 编码失败')
        else:
            self.writer.release()

    def verify(self):
        if self.ffmpeg:
            subprocess.run([self.ffmpeg, '-v', 'error', '-xerror', '-threads', '1',
                            '-i', self.path, '-f', 'null', '-'], check=True)
        else:
            import cv2
            reader = cv2.VideoCapture(self.path)
            try:
                if not self.frames or not all(reader.read()[0] for _ in range(self.frames)):
                    raise RuntimeError('MP4 解码校验失败')
            finally:
                reader.release()
