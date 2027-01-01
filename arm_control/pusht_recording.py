"""Render the measured MuJoCo states of a rules benchmark into one GIF."""

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .pusht_mujoco_rules import camera


class FiveSceneRecorder:
    def __init__(self, count):
        self.count = count
        self.frames, self.durations = [], []
        self.font = ImageFont.truetype('DejaVuSans.ttf', 14)
        self.bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 16)
        self.title = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
        self.renderer = None

    def _canvas(self):
        canvas = Image.new('RGB', (840, 421), '#111a26')
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 11), 'DeepArm / PushT — image-based rules', font=self.title, fill='#edf5ff')
        return canvas, draw

    def _save_frame(self, image, duration):
        self.frames.append(image.quantize(colors=160, method=Image.Quantize.FASTOCTREE))
        self.durations.append(duration)

    def start(self, scene, label):
        self.label, self.next_time, self.last_phase = label, 0., None
        self.last_contact = False
        self.renderer = mj.Renderer(scene.model, height=230, width=302)
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        self.side = camera((0., -.29, .26), 1.26, 135., -25.)
        self.top = 'table_observer'
        self.detail = camera((0., -.46, .36), .34, 140., -20.)
        self._draw(scene, 'START', False, 0, 1050)
        self.next_time = scene.data.time

    def _draw(self, scene, phase, contact, step, duration, result=None):
        canvas, draw = self._canvas()
        draw.text((16, 44), self.label, font=self.bold, fill='#86d9b3')
        draw.text((824, 45), f't = {scene.data.time:.1f} s   |   {phase}', font=self.font, fill='#b7c8de', anchor='ra')
        pickup = phase in ('CLOSE JAWS', 'LIFT PEN')
        if pickup and scene.grasped:
            self.detail.lookat[:] = scene.data.geom('pen_grip').xpos
        view = self.detail if pickup else self.top
        for x, view, title in ((14, self.side, 'ARM AND PUSHER'),
                               (424, view, 'LIVE GRIP DETAIL' if pickup else 'CALIBRATED CAMERA')):
            self.renderer.update_scene(scene.data, view, self.options)
            canvas.paste(Image.fromarray(self.renderer.render()).resize((402, 306), Image.Resampling.BILINEAR), (x, 72))
            draw.text((x, 385), title, font=self.bold, fill='#edf5ff')
        coverage = scene.overlap()  # displayed evaluation only
        text = f'Push {step:02d}   |   overlap {coverage:.2%}   |   contact {"yes" if contact else "—"}'
        if pickup:
            text = 'Free pen on support   |   ' + ('both jaws in contact' if contact else 'jaws open / closing')
        if result is not None:
            text = f'{result["completed_pushes"]} pushes   |   {coverage:.2%}   |   max pen slip {result["pen_tip_peak_slip_mm"]:.2f} mm'
        draw.text((824, 405), text, font=self.font, fill='#86d9b3', anchor='ra')
        self._save_frame(canvas, duration)

    def capture(self, scene, phase, contact, step):
        now = scene.data.time
        new_contact = contact and not self.last_contact and phase == 'PUSH'
        self.last_contact = contact
        if phase == self.last_phase and not new_contact and now < self.next_time:
            return
        if phase in ('APPROACH ABOVE', 'LOWER', 'WITHDRAW UP', 'CLEAR CAMERA', 'SETTLE'):
            self.next_time = now + 3.
        else:
            self.next_time = now + .32
        self.last_phase = phase
        self._draw(scene, phase, contact, step, 95)

    def finish(self, scene, result):
        self._draw(scene, 'FINAL', False, result['completed_pushes'], 1800, result)

    def end_case(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def save(self, path, results):
        canvas, draw = self._canvas()
        draw.text((15, 53), f'{len(results)} scenarios / Final measured overlap', font=self.bold, fill='#86d9b3')
        for index, row in enumerate(results):
            y = 101 + index * 46
            draw.text((25, y), row['case'], font=self.bold, fill='#edf5ff')
            draw.text((815, y), f'{row["final_overlap"]:.2%}     {row["completed_pushes"]} pushes',
                      font=self.bold, fill='#86d9b3', anchor='ra')
        draw.text((25, 373), 'Closed loop from camera pose  |  No replayed action list  |  No simulated trial pushes',
                  font=self.font, fill='#b7c8de')
        self._save_frame(canvas, 2800)
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=self.durations,
                            loop=0, optimize=True)
