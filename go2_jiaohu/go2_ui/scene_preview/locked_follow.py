"""Inspection-only color/target-lock adapter for the existing SDK follower."""
from collections import OrderedDict
import threading
import time

from go2_ui.person_follow import PersonFollowSession


class LockedPeople:
    """Filter the existing detector through the existing RGB-D PersonTrack.

    Only an explicit lock seeds identity. Missing/ambiguous targets return no
    detections, allowing the unchanged SDK controller to stop rather than switch.
    """
    def __init__(self, people, project):
        self.people, self.project = people, project
        self._samples = OrderedDict()
        self._lock = threading.Lock()
        self._tracker = None

    @property
    def locked(self):
        with self._lock:
            return self._tracker is not None

    def remember(self, sample):
        if sample is None:
            return
        with self._lock:
            self._samples[id(sample.color)] = sample
            self._samples.move_to_end(id(sample.color))
            while len(self._samples) > 8:
                self._samples.popitem(last=False)

    def lock_to(self, sample, box):
        from voice.person_follow import PersonTrack, depth_cloud
        if time.monotonic()-sample.captured_monotonic > .20:
            raise ValueError('候选画面已过期，请等待新画面后锁定')
        tracker = PersonTrack()
        cloud = depth_cloud(sample, dict(height=.25, rpy=(0., 0., 0.)), self.project)
        tracker.update([box], sample, cloud, self.project)
        with self._lock:
            self._tracker = tracker

    def unlock(self):
        with self._lock:
            self._tracker = None

    def detect(self, frame):
        from voice.person_follow import TargetUncertain, depth_cloud, match_person
        boxes = self.people.detect(frame)
        with self._lock:
            tracker = self._tracker
            if tracker is None:
                return boxes
            sample = self._samples.get(id(frame))
            if sample is None or time.monotonic()-sample.captured_monotonic > .20:
                return []
            if sample.captured_monotonic == tracker.last_seen:
                try:
                    return [match_person(boxes, tracker.box, frame, tracker.anchor)]
                except ValueError:
                    return []
            if sample.captured_monotonic < tracker.last_seen:
                return []
            try:
                cloud = depth_cloud(sample, dict(height=.25, rpy=(0., 0., 0.)), self.project)
                box, _ = tracker.update(boxes, sample, cloud, self.project)
                return [box]
            except (TargetUncertain, ValueError):
                return []

    def close(self):
        self.unlock()
        self.people.close()
        with self._lock:
            self._samples.clear()


class RememberingCamera:
    def __init__(self, camera, people):
        self.camera, self.people = camera, people

    def start(self):
        self.camera.start()

    def snapshot(self):
        sample = self.camera.snapshot()
        self.people.remember(sample)
        return sample

    def close(self):
        self.camera.close()


class LockedFollowSession(PersonFollowSession):
    def __init__(self, depth_widget, parent=None, *, camera_factory=None, people=None,
                 controller_factory=None, project=None):
        super().__init__(depth_widget, parent, controller_factory=controller_factory, project=project)
        self._raw_camera_factory, self._raw_people = camera_factory, people
        self._locked_people = None
        self._picked = None
        self._selection_invalid = False
        self._candidate = None
        self._candidate_sample = None
        self._target_crop = None
        self._was_moving = self._unlock_pending = False

    def open(self):
        if self.active:
            return False
        from deploy.person_follow import FollowCamera
        from voice.person_detector import PersonDetector
        self._locked_people = LockedPeople(self._raw_people or PersonDetector(confidence=.35), self._project)
        self._people = self._locked_people
        factory = self._raw_camera_factory or (lambda: FollowCamera(view='color'))
        def make_camera():
            # Base.open resolves/validates calibration within its existing
            # error-cleanup path before it transfers camera ownership.
            self._locked_people.project = self._project
            return RememberingCamera(factory(), self._locked_people)
        self._camera_factory = make_camera
        return super().open()

    def _set_status(self, message):
        message = message.replace('广角', '彩色').replace('点击“开始跟随”', '点击“锁定”')
        message = message.replace('按空格重新锁定', '请点击“锁定”重新确认目标')
        message = message.replace('按空格重新启动', '请点击“锁定”重新启动')
        super()._set_status(message)

    def _choose(self, sample, boxes):
        if not boxes or self._selection_invalid:
            return None
        if self._picked is not None:
            from voice.person_follow import match_person, person_appearance
            original, box = self._picked
            try:
                selected = match_person(boxes, box, sample.color, person_appearance(original.color, box))
                self._picked = sample, selected
                return selected
            except ValueError:
                return None
        # A visible default candidate; the user can click another person's box.
        return min(boxes, key=lambda box: ((box[0]+box[2])*.5-.5)**2+((box[1]+box[3])*.5-.5)**2)

    def select_target(self, u, v):
        if self.motion_active or self.closing or self._last_result is None:
            return False
        sample, boxes = self._last_result[:2]
        if time.monotonic()-sample.captured_monotonic > .20:
            self._set_status('检测画面已过期，请等待新画面后选择')
            return False
        choices = [box for box in boxes if box[0] <= u <= box[2] and box[1] <= v <= box[3]]
        if len(choices) != 1:
            self._selection_invalid = True
            self._candidate = self._target_crop = None
            self._set_status('请点击一个清晰的人物框；重叠人物请等待分开后再选')
            return False
        self._picked = sample, tuple(choices[0])
        self._selection_invalid = False
        self._candidate_sample, self._candidate = sample, tuple(choices[0])
        self._set_status('已选择候选目标，点击“锁定”后开始跟随')
        self._update_target_crop()
        return True

    def lock_target(self, speed=.35, distance=1.5):
        if self.motion_active or self.closing or not self._ready or self._candidate is None:
            self._set_status('请先等待人物检测和候选目标就绪，再点击“锁定”')
            return False
        try:
            from voice.near_approach import box_iou
            boxes = self._last_result[1] if self._last_result is not None else []
            if any(tuple(other) != tuple(self._candidate) and box_iou(other, self._candidate) > .12
                   for other in boxes):
                raise ValueError('目标与其他人物重叠，请等待分开后再锁定')
            self._locked_people.lock_to(self._candidate_sample, self._candidate)
        except ValueError as error:
            self._set_status('暂不能锁定：'+str(error))
            return False
        if not super().start_motion(speed, distance):
            self._locked_people.unlock()
            return False
        self._was_moving = True
        self._unlock_pending = False
        self._set_status('已锁定目标，正在启动跟随；不区分陌生人和库内人员')
        return True

    def start_motion(self, speed=.35, distance=1.5):
        # Also protect the inherited controls: no alternate route skips locking.
        return self.lock_target(speed, distance)

    def stop_motion(self):
        self._unlock_pending = True
        super().stop_motion()

    def _update_target_crop(self):
        sample, box = self._candidate_sample, self._candidate
        self._target_crop = None
        if sample is not None and box is not None and time.monotonic()-sample.captured_monotonic <= .25:
            height, width = sample.color.shape[:2]
            x1, y1, x2, y2 = box
            left, top = max(0, round(x1*width)), max(0, round(y1*height))
            right, bottom = min(width, round(x2*width)), min(height, round(y2*height))
            if right > left and bottom > top:
                self._target_crop = sample.color[top:bottom, left:right].copy()

    def _poll_preview(self):
        super()._poll_preview()
        if self._was_moving and not self.motion_active:
            self._locked_people.unlock()
            self._was_moving = self._unlock_pending = False
            self._picked = self._last_result = None
            self._selection_invalid = False
        self._candidate = self._candidate_sample = None
        if self.motion_active:
            with self._lock:
                feedback = self._feedback_frame
            if feedback is not None and time.monotonic()-feedback['sample'].captured_monotonic <= .20:
                self._candidate_sample, self._candidate = feedback['sample'], feedback['box']
        elif self._last_result is not None:
            sample, boxes = self._last_result[:2]
            if time.monotonic()-sample.captured_monotonic <= .20:
                self._candidate_sample, self._candidate = sample, self._choose(sample, boxes)
        self._update_target_crop()
        if self._candidate is not None and self._frame is not None:
            import cv2
            from deploy.person_follow import draw_result
            source = self._candidate_sample
            boxes = [self._candidate] if self.motion_active else self._last_result[1]
            self._frame = draw_result(source, boxes, caption='LOCKED' if self.motion_active else 'SELECT THEN LOCK', show_controls=False)
            height, width = self._frame.shape[:2]
            x1, y1, x2, y2 = self._candidate
            cv2.rectangle(self._frame, (round(x1*width), round(y1*height)),
                          (round(x2*width), round(y2*height)), (80, 230, 140), 3)

    def tracking_snapshot(self):
        fresh = (self._candidate_sample is not None and
                 time.monotonic()-self._candidate_sample.captured_monotonic <= .25)
        return {'enabled': self.active, 'closing': self.closing, 'locked': self.motion_active,
                'ready': self._ready and fresh and self._candidate is not None,
                'stopping': self._unlock_pending and self.motion_active,
                'crop': self._target_crop if fresh and not self.closing else None,
                'status': self._status, 'color_view': True}
