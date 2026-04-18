
import csv
import math
import os
import random
import time
from datetime import datetime

import numpy as np
from psychopy import core, gui, visual
from psychopy.hardware import keyboard
from psychopy.sound import Sound

FULLSCREEN = False
WINDOW_SIZE = (1280, 720)
BG_COLOR = (-0.15, -0.10, -0.05)
GROUND_Y = -0.28

FORMAL_TRIALS = 50
PRACTICE_TRIALS = 8

PREP_DURATION = 0.40
AIM_TIMEOUT = 1.60
COLOR_FEEDBACK_DURATION = 0.32
ACTION_DURATION = 0.52

HURDLE_SPEED = 0.70      # height units / second
BG_SPEED = 0.35
PREP_TRIGGER_X = 0.05    # cue delayed so jump aligns with hurdle

TRIGGER_MODE = 'mock'    # 'mock', 'serial', 'parallel'
SERIAL_PORT = 'COM3'
SERIAL_BAUD = 115200
PARALLEL_ADDRESS = 0x0378
TRIGGER_PULSE_WIDTH = 0.005
USE_ASCII_SERIAL = False
SEND_PRACTICE_TRIGGERS = False

MAX_CROSSES_DISPLAY = 8
START_DIFFICULTY = 2
PRACTICE_DIFFICULTY = 0

CHASER_IMAGE_NAME = 'chaser_sprite.png'
CHASER_SIZE = (0.105, 0.205)
CHASER_FOOT_OFFSET = 0.010

JUMP_HEIGHT = 0.145
JUMP_PHASE_SHIFT = 0.10
JUMP_PHASE_SCALE = 0.82

ZONE_WIDTHS   = np.array([70, 62, 55, 48, 42, 37, 33, 29, 25, 22], dtype=float)
POINTER_SPEEDS = np.array([80, 92, 104, 116, 128, 140, 152, 164, 176, 188], dtype=float)
DIFF_MIN = 0
DIFF_MAX = len(ZONE_WIDTHS) - 1

TRIG = {
    'GAME_START':        11,
    'GAME_END':          12,
    'PREP_CIRCLE_ONSET': 21,
    'ARC_ONSET':         22,
    'RESPONSE':          31,
    'RESPONSE_EARLY':    32,
    'MISS':              33,
    'FEEDBACK_SUCCESS':  41,
    'FEEDBACK_FAILURE':  42,
}


class TriggerDevice:
    def __init__(self, mode='mock', serial_port='COM3', serial_baud=115200,
                 parallel_address=0x0378, pulse_width=0.005, use_ascii_serial=False):
        self.mode = mode.lower()
        self.serial_port = None
        self.parallel_port = None
        self.parallel_mod = None
        self.pulse_width = pulse_width
        self.use_ascii_serial = use_ascii_serial
        self._reset_at = None

        if self.mode == 'serial':
            import serial
            self.serial_port = serial.Serial(serial_port, baudrate=serial_baud, timeout=0)
            self._write_serial(0)
        elif self.mode == 'parallel':
            from psychopy import parallel
            self.parallel_mod = parallel
            try:
                self.parallel_port = parallel.ParallelPort(address=parallel_address)
                self.parallel_port.setData(0)
            except Exception:
                parallel.setPortAddress(parallel_address)
                parallel.setData(0)
        elif self.mode != 'mock':
            raise ValueError(f"Unknown trigger mode: {mode}")

    def _write_serial(self, code):
        if self.use_ascii_serial:
            self.serial_port.write(str(code).encode('ascii'))
        else:
            self.serial_port.write(bytes([int(code) & 0xFF]))

    def _write_parallel(self, code):
        if self.parallel_port is not None:
            self.parallel_port.setData(int(code))
        else:
            self.parallel_mod.setData(int(code))

    def send(self, code):
        code = int(code)
        if self.mode == 'serial':
            self._write_serial(code)
        elif self.mode == 'parallel':
            self._write_parallel(code)
        else:
            print(f"TRIGGER {code} @ {time.perf_counter():.6f}")
        self._reset_at = time.perf_counter() + self.pulse_width

    def update(self):
        if self._reset_at is not None and time.perf_counter() >= self._reset_at:
            if self.mode == 'serial':
                self._write_serial(0)
            elif self.mode == 'parallel':
                self._write_parallel(0)
            self._reset_at = None

    def close(self):
        try:
            if self.mode == 'serial' and self.serial_port is not None:
                self._write_serial(0)
                self.serial_port.close()
        except Exception:
            pass


def semi_arc_vertices(center, radius, start_deg, end_deg, n=80):
    angles = np.deg2rad(np.linspace(start_deg, end_deg, n))
    xs = center[0] + radius * np.cos(angles)
    ys = center[1] + radius * np.sin(angles)
    return np.column_stack([xs, ys])


def wedge_vertices(center, radius, start_deg, end_deg, n=40):
    arc = semi_arc_vertices(center, radius, start_deg, end_deg, n=n)
    return np.vstack([np.array(center), arc, np.array(center)])


def angle_inside_zone(angle_deg, zone_center_deg, zone_width_deg):
    low  = zone_center_deg - zone_width_deg / 2.0
    high = zone_center_deg + zone_width_deg / 2.0
    return low <= angle_deg <= high


def ease_in_out(t):
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def update_difficulty(success, difficulty, success_streak, fail_streak):
    if success:
        success_streak += 1
        fail_streak = 0
        if success_streak >= 3 and difficulty < DIFF_MAX:
            difficulty += 1
            success_streak = 0
    else:
        fail_streak += 1
        success_streak = 0
        if fail_streak >= 2 and difficulty > DIFF_MIN:
            difficulty -= 1
            fail_streak = 0
    return difficulty, success_streak, fail_streak


def save_rows(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_background_stripes(win):
    stripes = []
    for x in np.linspace(-0.65, 0.65, 10):
        stripes.append(visual.Rect(
            win, width=0.08, height=0.02,
            pos=(x, GROUND_Y - 0.02),
            fillColor=(0.45, 0.35, 0.20), lineColor=None, autoLog=False,
        ))
    return stripes


def draw_runner(parts, x, y, run_phase=0.0, jump_offset=0.0):
    bob = 0.005 * math.sin(run_phase * 10.0)
    y0 = y + bob + jump_offset
    parts['body'].pos  = (x, y0 + 0.045)
    parts['head'].pos  = (x, y0 + 0.090)
    parts['leg1'].start = (x - 0.010, y0 + 0.010)
    parts['leg1'].end   = (x - 0.020, y0 - 0.045)
    parts['leg2'].start = (x + 0.008, y0 + 0.012)
    parts['leg2'].end   = (x + 0.020, y0 - 0.040)
    parts['arm'].start  = (x + 0.010, y0 + 0.050)
    parts['arm'].end    = (x + 0.040, y0 + 0.030)
    for stim in parts.values():
        stim.draw()


def draw_fallback_chaser(parts, x, y, lunge=0.0, run_phase=0.0):
    bob = 0.004 * math.sin(run_phase * 8.0 + 0.8)
    x0, y0 = x + lunge, y + bob
    parts['body'].pos   = (x0, y0 + 0.045)
    parts['head'].pos   = (x0 + 0.035, y0 + 0.075)
    parts['tail'].start = (x0 - 0.040, y0 + 0.055)
    parts['tail'].end   = (x0 - 0.090, y0 + 0.085)
    parts['leg1'].start = (x0 - 0.015, y0 + 0.015)
    parts['leg1'].end   = (x0 - 0.020, y0 - 0.040)
    parts['leg2'].start = (x0 + 0.015, y0 + 0.015)
    parts['leg2'].end   = (x0 + 0.020, y0 - 0.040)
    for stim in parts.values():
        stim.draw()


def draw_image_chaser(sprite, x, y, lunge=0.0, run_phase=0.0):
    bob = 0.004 * math.sin(run_phase * 8.0 + 0.8)
    sprite.pos = (x + lunge, y + bob + CHASER_SIZE[1] / 2.0 - CHASER_FOOT_OFFSET)
    sprite.draw()


def jump_profile(t):
    # slightly delayed arc so the hurdle passes under near mid-jump
    jt = max(0.0, min(1.0, (t - JUMP_PHASE_SHIFT) / JUMP_PHASE_SCALE))
    return math.sin(math.pi * jt) ** 0.92


def main():
    exp_info = {'participant': '001', 'session': '001'}
    dlg = gui.DlgFromDict(exp_info, title='Dino Flow Task', order=['participant', 'session'])
    if not dlg.OK:
        core.quit()

    os.makedirs('data', exist_ok=True)
    stamp    = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_csv  = os.path.join('data', f"sub-{exp_info['participant']}_ses-{exp_info['session']}_{stamp}.csv")

    win = visual.Window(
        size=WINDOW_SIZE, fullscr=FULLSCREEN,
        units='height', color=BG_COLOR, allowGUI=True,
    )
    frame_rate = win.getActualFrameRate() or 60.0
    if frame_rate < 1:
        frame_rate = 60.0

    kb           = keyboard.Keyboard()
    global_clock = core.Clock()
    trigger      = TriggerDevice(
        mode=TRIGGER_MODE, serial_port=SERIAL_PORT, serial_baud=SERIAL_BAUD,
        parallel_address=PARALLEL_ADDRESS, pulse_width=TRIGGER_PULSE_WIDTH,
        use_ascii_serial=USE_ASCII_SERIAL,
    )

    correct_sound = Sound(880, secs=0.10, stereo=True)
    error_sound   = Sound(220, secs=0.14, stereo=True)

    sky    = visual.Rect(win, width=2.0, height=2.0, pos=(0, 0.2),
                         fillColor=(-0.25, -0.10, 0.10), lineColor=None, autoLog=False)
    ground = visual.Rect(win, width=2.0, height=0.18, pos=(0, GROUND_Y - 0.10),
                         fillColor=(-0.10, -0.35, -0.20), lineColor=None, autoLog=False)
    stripes = make_background_stripes(win)

    runner_parts = {
        'body': visual.Rect(win, width=0.025, height=0.065, fillColor='white', lineColor=None, autoLog=False),
        'head': visual.Circle(win, radius=0.017, fillColor='white', lineColor=None, autoLog=False),
        'leg1': visual.Line(win, lineWidth=4, lineColor='white', autoLog=False),
        'leg2': visual.Line(win, lineWidth=4, lineColor='white', autoLog=False),
        'arm':  visual.Line(win, lineWidth=3, lineColor='white', autoLog=False),
    }

    chaser_path   = os.path.join(os.path.dirname(os.path.abspath(__file__)), CHASER_IMAGE_NAME)
    chaser_sprite = None
    fallback_chaser_parts = None
    if os.path.exists(chaser_path):
        chaser_sprite = visual.ImageStim(win, image=chaser_path, size=CHASER_SIZE,
                                         interpolate=True, autoLog=False)
    else:
        fallback_chaser_parts = {
            'body': visual.Rect(win, width=0.085, height=0.055, fillColor='black', lineColor=None, autoLog=False),
            'head': visual.Circle(win, radius=0.020, fillColor='black', lineColor=None, autoLog=False),
            'tail': visual.Line(win, lineWidth=5, lineColor='black', autoLog=False),
            'leg1': visual.Line(win, lineWidth=5, lineColor='black', autoLog=False),
            'leg2': visual.Line(win, lineWidth=5, lineColor='black', autoLog=False),
        }

    hurdle = visual.Rect(win, width=0.020, height=0.090, pos=(0.60, GROUND_Y + 0.038),
                         fillColor='saddlebrown', lineColor=None, autoLog=False)

    prep_circle = visual.Circle(win, radius=0.025, pos=(0.10, 0.15),
                                fillColor='gold', lineColor='white', lineWidth=2,
                                opacity=0.95, autoLog=False)

    arc_center  = (0.10, 0.02)
    arc_radius  = 0.13
    arc_outline = visual.ShapeStim(win, vertices=semi_arc_vertices(arc_center, arc_radius, 180, 0),
                                   closeShape=False, lineWidth=5, lineColor='white',
                                   fillColor=None, autoLog=False)
    target_wedge = visual.ShapeStim(win, vertices=wedge_vertices(arc_center, arc_radius, 80, 100),
                                    closeShape=True, lineColor=None, fillColor='gold',
                                    opacity=0.45, autoLog=False)
    pointer = visual.Line(win, start=arc_center,
                          end=(arc_center[0], arc_center[1] + arc_radius),
                          lineWidth=5, lineColor='white', autoLog=False)

    score_text = visual.TextStim(win, text='', pos=(-0.60, 0.31), height=0.030,
                                 color='white', alignText='left', anchorHoriz='left', autoLog=False)
    diff_text  = visual.TextStim(win, text='', pos=(0.32, 0.31), height=0.030,
                                 color='white', alignText='left', anchorHoriz='left', autoLog=False)
    phase_text = visual.TextStim(win, text='', pos=(0.0, 0.31), height=0.030, color='white', autoLog=False)
    footer_text = visual.TextStim(win, text='Press Esc to quit', pos=(0, -0.34),
                                  height=0.022, color='white', autoLog=False)

    mistakes_panel = visual.Rect(win, width=0.36, height=0.12, pos=(-0.49, 0.18),
                                 fillColor=(-0.30, -0.24, -0.18), lineColor='white',
                                 lineWidth=1, opacity=0.70, autoLog=False)
    mistakes_label = visual.TextStim(win, text='Misses', pos=(-0.63, 0.20), height=0.026,
                                     color='white', alignText='left', anchorHoriz='left', autoLog=False)
    mistakes_total = visual.TextStim(win, text='', pos=(-0.63, 0.15), height=0.026,
                                     color='white', alignText='left', anchorHoriz='left', autoLog=False)

    hit_marks = []
    for row in range(2):
        for col in range(4):
            hit_marks.append(visual.TextStim(
                win, text='✗',
                pos=(-0.49 + col * 0.055, 0.205 - row * 0.045),
                height=0.050, color='red', opacity=0.16, autoLog=False,
            ))
    extra_hits_text = visual.TextStim(win, text='', pos=(-0.36, 0.15),
                                      height=0.024, color='white', autoLog=False)

    def draw_scene(hurdle_x, show_prep=False, show_arc=False, wedge_color='gold',
                   jump_offset=0.0, dino_lunge=0.0, run_phase=0.0,
                   score=0, difficulty=0, hits=0, phase_label='Main Task'):
        sky.draw()
        ground.draw()
        for stripe in stripes:
            stripe.draw()

        hurdle.pos = (hurdle_x, GROUND_Y + 0.038)
        hurdle.draw()

        if chaser_sprite is not None:
            draw_image_chaser(chaser_sprite, x=-0.63, y=GROUND_Y + 0.02,
                              lunge=dino_lunge, run_phase=run_phase)
        else:
            draw_fallback_chaser(fallback_chaser_parts, x=-0.63, y=GROUND_Y + 0.02,
                                 lunge=dino_lunge, run_phase=run_phase)

        draw_runner(runner_parts, x=-0.42, y=GROUND_Y + 0.02,
                    run_phase=run_phase, jump_offset=jump_offset)

        if show_prep:
            prep_circle.draw()
        if show_arc:
            target_wedge.fillColor = wedge_color
            target_wedge.draw()
            arc_outline.draw()
            pointer.draw()

        score_text.text = f'Score: {score}'
        diff_text.text  = f'Level: {difficulty + 1}'
        phase_text.text = phase_label
        score_text.draw()
        phase_text.draw()
        diff_text.draw()

        mistakes_panel.draw()
        mistakes_label.draw()
        mistakes_total.text = f'Total: {hits}'
        mistakes_total.draw()
        shown = min(hits, MAX_CROSSES_DISPLAY)
        for i, mark in enumerate(hit_marks):
            mark.opacity = 1.0 if i < shown else 0.16
            mark.draw()
        extra_hits_text.text = f'+{hits - MAX_CROSSES_DISPLAY}' if hits > MAX_CROSSES_DISPLAY else ''
        extra_hits_text.draw()
        footer_text.draw()

    def show_message_screen(title, lines, wait_for_space=True):
        kb.clearEvents()
        n = len(lines)
        if n >= 8:
            lh, spacing, start_y = 0.027, 0.050, 0.16
        elif n >= 6:
            lh, spacing, start_y = 0.029, 0.058, 0.12
        else:
            lh, spacing, start_y = 0.032, 0.070, 0.06

        title_stim = visual.TextStim(win, text=title, pos=(0, 0.27), height=0.050,
                                     color='white', autoLog=False)
        line_stims = [
            visual.TextStim(win, text=line, pos=(0, start_y - i * spacing),
                            height=lh, color='white', wrapWidth=1.15, autoLog=False)
            for i, line in enumerate(lines)
        ]
        footer = visual.TextStim(win, text='Press Esc to quit', pos=(0, -0.34),
                                 height=0.024, color='white', autoLog=False)

        while True:
            sky.draw()
            ground.draw()
            title_stim.draw()
            for stim in line_stims:
                stim.draw()
            footer.draw()
            win.flip()
            trigger.update()
            for key in kb.getKeys(['space', 'escape'], waitRelease=False):
                if key.name == 'escape':
                    trigger.close()
                    win.close()
                    core.quit()
                if wait_for_space and key.name == 'space':
                    return
            if not wait_for_space:
                return

    show_message_screen(
        'Dino Flow Task',
        [
            'In this game, your goal is to help the runner jump over each hurdle.',
            'Each trial begins with a yellow preparation circle.',
            'After that, a semicircular timing bar will appear.',
            'Press the SPACE key when the moving pointer enters the yellow target zone.',
            'If you respond at the correct time, the bar will turn green and the runner will jump over the hurdle.',
            'If you respond too early, too late, or miss the target zone, the bar will turn red and the dinosaur will catch the runner once.',
            f'You will first complete {PRACTICE_TRIALS} practice trials.',
            f'After that, the formal task will begin and you will complete {FORMAL_TRIALS} trials.',
            'Press SPACE to start the practice trials.',
        ]
    )

    rows = []
    score = 0
    hits  = 0
    difficulty     = START_DIFFICULTY
    success_streak = 0
    fail_streak    = 0
    game_started   = False

    global_clock.reset()

    trial_plan  = [('practice', i + 1) for i in range(PRACTICE_TRIALS)]
    trial_plan += [('formal',   i + 1) for i in range(FORMAL_TRIALS)]

    for phase, trial_in_phase in trial_plan:
        is_practice  = phase == 'practice'
        phase_label  = 'Practice' if is_practice else 'Main Task'

        if is_practice:
            current_difficulty = PRACTICE_DIFFICULTY
        else:
            current_difficulty = difficulty
            if not game_started:
                win.callOnFlip(trigger.send, TRIG['GAME_START'])
                game_started = True

        zone_width   = float(ZONE_WIDTHS[current_difficulty])
        pointer_speed = float(POINTER_SPEEDS[current_difficulty])
        zone_center  = 90.0
        zone_start   = zone_center - zone_width / 2.0
        zone_end     = zone_center + zone_width / 2.0
        target_wedge.vertices = wedge_vertices(arc_center, arc_radius, zone_start, zone_end)

        hurdle_x        = random.uniform(0.62, 0.78)
        stage           = 'running'
        stage_clock     = core.Clock()
        stage_clock.reset()
        kb.clearEvents()
        last_frame_t    = global_clock.getTime()

        pointer_angle     = random.choice([0.0, 180.0])
        pointer_direction = 1.0 if pointer_angle <= 1.0 else -1.0
        rt             = None
        key_name       = None
        response_angle = None
        success        = False
        early_press    = False
        miss           = False

        feedback_code          = None
        feedback_sound         = None
        feedback_onset_pending = False

        def maybe_send_trigger(code):
            if not is_practice or SEND_PRACTICE_TRIGGERS:
                trigger.send(code)

        def maybe_flip_trigger(code):
            if not is_practice or SEND_PRACTICE_TRIGGERS:
                win.callOnFlip(trigger.send, code)

        while True:
            now  = global_clock.getTime()
            dt   = now - last_frame_t
            if dt <= 0:
                dt = 1.0 / frame_rate
            last_frame_t = now
            run_phase    = now

            for stripe in stripes:
                sx, sy = stripe.pos
                sx -= BG_SPEED * dt
                if sx < -0.70:
                    sx += 1.40
                stripe.pos = (sx, sy)

            if stage in ('running', 'prep', 'action'):
                hurdle_x -= HURDLE_SPEED * dt

            keys = kb.getKeys(['space', 'escape'], waitRelease=False)
            for key in keys:
                if key.name == 'escape':
                    trigger.close()
                    win.close()
                    core.quit()

            if stage == 'running':
                for key in keys:
                    if key.name == 'space':
                        early_press = True
                        maybe_send_trigger(TRIG['RESPONSE_EARLY'])
                if hurdle_x <= PREP_TRIGGER_X:
                    stage = 'prep'
                    stage_clock.reset()
                    maybe_flip_trigger(TRIG['PREP_CIRCLE_ONSET'])

            elif stage == 'prep':
                for key in keys:
                    if key.name == 'space':
                        early_press = True
                        maybe_send_trigger(TRIG['RESPONSE_EARLY'])
                if stage_clock.getTime() >= PREP_DURATION:
                    stage = 'aiming'
                    stage_clock.reset()
                    kb.clearEvents()
                    win.callOnFlip(kb.clock.reset)
                    maybe_flip_trigger(TRIG['ARC_ONSET'])

            elif stage == 'aiming':
                pointer_angle += pointer_direction * pointer_speed * dt
                if pointer_angle >= 180.0:
                    pointer_angle = 180.0
                    pointer_direction = -1.0
                elif pointer_angle <= 0.0:
                    pointer_angle = 0.0
                    pointer_direction = 1.0

                ang = math.radians(pointer_angle)
                pointer.end = (
                    arc_center[0] + arc_radius * math.cos(ang),
                    arc_center[1] + arc_radius * math.sin(ang),
                )

                for key in keys:
                    if key.name == 'space':
                        key_name       = key.name
                        rt             = key.rt
                        response_angle = pointer_angle
                        maybe_send_trigger(TRIG['RESPONSE'])
                        success = angle_inside_zone(pointer_angle, zone_center, zone_width)
                        if success:
                            if not is_practice:
                                score += 1
                            feedback_code  = TRIG['FEEDBACK_SUCCESS']
                            feedback_sound = correct_sound
                        else:
                            if not is_practice:
                                hits += 1
                            feedback_code  = TRIG['FEEDBACK_FAILURE']
                            feedback_sound = error_sound
                        stage = 'feedback_pending'
                        stage_clock.reset()
                        feedback_onset_pending = True
                        break

                if stage == 'aiming' and stage_clock.getTime() >= AIM_TIMEOUT:
                    miss = True
                    if not is_practice:
                        hits += 1
                    feedback_code  = TRIG['FEEDBACK_FAILURE']
                    feedback_sound = error_sound
                    maybe_send_trigger(TRIG['MISS'])
                    stage = 'feedback_pending'
                    stage_clock.reset()
                    feedback_onset_pending = True

            elif stage == 'feedback_pending':
                if feedback_onset_pending:
                    maybe_flip_trigger(feedback_code)
                    win.callOnFlip(feedback_sound.play)
                    win.callOnFlip(stage_clock.reset)
                    feedback_onset_pending = False
                    stage = 'feedback_color'

            elif stage == 'feedback_color':
                if stage_clock.getTime() >= COLOR_FEEDBACK_DURATION:
                    stage = 'action'
                    stage_clock.reset()

            elif stage == 'action':
                if stage_clock.getTime() >= ACTION_DURATION:
                    break

            # draw
            common_kw = dict(run_phase=run_phase, score=score,
                             difficulty=current_difficulty, hits=hits,
                             phase_label=phase_label)
            if stage == 'running':
                draw_scene(hurdle_x, show_prep=False, show_arc=False,
                           jump_offset=0.0, dino_lunge=0.0, **common_kw)
            elif stage == 'prep':
                draw_scene(hurdle_x, show_prep=True, show_arc=False,
                           jump_offset=0.0, dino_lunge=0.0, **common_kw)
            elif stage == 'aiming':
                draw_scene(hurdle_x, show_prep=False, show_arc=True,
                           wedge_color='gold', jump_offset=0.0, dino_lunge=0.0, **common_kw)
            elif stage in ('feedback_pending', 'feedback_color'):
                draw_scene(hurdle_x, show_prep=False, show_arc=True,
                           wedge_color='limegreen' if success else 'firebrick',
                           jump_offset=0.0, dino_lunge=0.0, **common_kw)
            elif stage == 'action':
                t = stage_clock.getTime() / ACTION_DURATION
                draw_scene(hurdle_x, show_prep=False, show_arc=False,
                           jump_offset=JUMP_HEIGHT * jump_profile(t) if success else 0.0,
                           dino_lunge=0.0 if success else 0.10 * ease_in_out(t),
                           **common_kw)

            win.flip()
            trigger.update()

        rows.append({
            'participant':      exp_info['participant'],
            'session':          exp_info['session'],
            'phase':            phase,
            'trial_in_phase':   trial_in_phase,
            'main_trial_index': trial_in_phase if not is_practice else '',
            'difficulty_level': current_difficulty + 1,
            'zone_width_deg':   zone_width,
            'pointer_speed_deg_s': pointer_speed,
            'key':              key_name,
            'rt_s':             rt,
            'response_angle_deg': response_angle,
            'success':          int(success),
            'miss':             int(miss),
            'early_press':      int(early_press),
            'score_total':      score,
            'hits_total':       hits,
            'timestamp_s':      global_clock.getTime(),
        })

        if not is_practice:
            difficulty, success_streak, fail_streak = update_difficulty(
                success=success, difficulty=difficulty,
                success_streak=success_streak, fail_streak=fail_streak,
            )
        elif trial_in_phase == PRACTICE_TRIALS:
            show_message_screen(
                'Practice Complete',
                [
                    'The practice block is complete.',
                    'Press SPACE to start the test trial.',
                    f'The formal task contains {FORMAL_TRIALS} trials.',
                ]
            )
            last_frame_t = global_clock.getTime()

    win.callOnFlip(trigger.send, TRIG['GAME_END'])
    show_message_screen(
        'Task Complete',
        [
            f'Main task finished: {FORMAL_TRIALS} trials.',
            f'Final score: {score}',
            'Press SPACE to finish.',
        ]
    )

    save_rows(rows, out_csv)
    trigger.close()
    win.close()
    core.quit()


if __name__ == '__main__':
    main()
