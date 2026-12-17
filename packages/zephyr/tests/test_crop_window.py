"""The crop window of ``zephyr predict --video --box-gui``, offscreen (needs the ``ui``
extra): every key and control reaches the saved clip list."""

import os
import tempfile
import tomllib
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from _clipfiles import touch_clip

HAS_UI = bool(find_spec("PySide6") and find_spec("pyqtgraph"))

if HAS_UI:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    from PySide6.QtTest import QTest

    from zephyr.annotate import frame_path, open_state
    from zephyr.crop_window import BoxWindow

    APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

NATIVE = (100, 80)
Key = QtCore.Qt.Key if HAS_UI else None


def _boxes(path: Path) -> dict[str, list[int] | None]:
    doc = tomllib.loads(path.read_text())
    return {Path(c["video"]).stem: c.get("box") for c in doc["clip"]}


def _layout(root: Path) -> Path:
    """Recording 1 (two parts), 2 and 3, a cached frame for every clip, no boxes."""
    videos = [
        touch_clip(root / "data", 1, 1),
        touch_clip(root / "data", 1, 2),
        touch_clip(root / "data", 2, 1),
        touch_clip(root / "data", 3, 1),
    ]
    lines = [f"[preprocess]\ntarget_size = {list(NATIVE)}\n"]
    lines += [f'[[clip]]\nvideo = "data/{v.name}"\n' for v in videos]
    path = root / "clips.toml"
    path.write_text("\n".join(lines))
    frames = root / "frames"
    frames.mkdir()
    for k, video in enumerate(videos):
        frame = np.full(NATIVE[::-1], 40 * k, np.uint8)
        np.save(frame_path(frames, video.resolve()), frame)
    return path


@unittest.skipUnless(HAS_UI, "needs the ui extra")
class BoxWindowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.list = _layout(self.root)
        self.frames = self.root / "frames"
        self.open()

    def open(self, **kwargs):
        state = open_state(self.list, self.frames, remote=True, box_size=32, **kwargs)
        self.window = BoxWindow(state, self.frames, self.list)
        self.window.resize(1000, 700)
        self.window.show()
        self.window.canvas.setFocus()
        APP.processEvents()
        self.state = state

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        APP.processEvents()
        self._tmp.cleanup()

    def key(self, key, modifier=None):
        QTest.keyClick(
            self.window.canvas, key, modifier or QtCore.Qt.KeyboardModifier.NoModifier
        )

    def click(self, x: float, y: float) -> None:
        scene = self.window.view.mapViewToScene(QtCore.QPointF(x, y))
        point = self.window.canvas.mapFromScene(scene)
        viewport = self.window.canvas.viewport()
        QTest.mouseClick(
            viewport, QtCore.Qt.MouseButton.LeftButton, pos=point, delay=300
        )

    def test_a_click_places_the_recordings_box_and_saves_it(self):
        self.click(50, 40)
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_1_part_1"], [34, 24, 32, 32])
        self.assertEqual(boxes["video_face_1_part_2"], [34, 24, 32, 32])
        self.assertIsNone(boxes["video_face_2_part_1"])
        self.assertEqual(self.window.progress_label.text(), "1 / 3 placed")
        item = self.window._items[self.state.key]
        self.assertEqual(item.text(2), "set")

    def test_arrows_nudge_and_shift_moves_ten(self):
        self.click(50, 40)
        self.key(Key.Key_Right)
        self.key(Key.Key_Down, QtCore.Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(_boxes(self.list)["video_face_1_part_1"], [35, 34, 32, 32])
        self.key(Key.Key_Left, QtCore.Qt.KeyboardModifier.ShiftModifier)
        self.key(Key.Key_Up)
        self.assertEqual(_boxes(self.list)["video_face_1_part_1"], [25, 33, 32, 32])

    def test_brackets_and_buttons_resize_every_box(self):
        self.click(50, 40)
        self.key(Key.Key_N)
        self.click(30, 30)
        self.key(Key.Key_BracketRight)
        self.assertEqual({b[2] for b in _boxes(self.list).values() if b}, {40})
        self.key(Key.Key_BracketLeft)
        self.key(Key.Key_BracketLeft)
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_2_part_1"], [18, 18, 24, 24])
        self.assertEqual(self.window.size_label.text(), "24")

    def test_n_and_p_move_between_recordings(self):
        self.key(Key.Key_N)
        self.key(Key.Key_N)
        self.assertEqual(self.state.recording.label, "data/3")
        self.key(Key.Key_N)
        self.assertEqual(self.state.recording.label, "data/3")
        self.key(Key.Key_P)
        self.assertEqual(self.state.recording.label, "data/2")
        self.assertIs(
            self.window.tree.currentItem(), self.window._items[self.state.key]
        )

    def test_c_copies_the_previous_recordings_box(self):
        self.click(20, 20)
        self.key(Key.Key_N)
        self.key(Key.Key_C)
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_2_part_1"], boxes["video_face_1_part_1"])

    def test_o_gives_one_clip_its_own_box(self):
        self.click(50, 40)
        self.key(Key.Key_2)
        self.assertEqual(self.state.clip.video.stem, "video_face_1_part_2")
        self.key(Key.Key_O)
        self.assertTrue(self.window.part_label.text().endswith("(own box)"))
        self.key(Key.Key_Right)
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_1_part_1"], [34, 24, 32, 32])
        self.assertEqual(boxes["video_face_1_part_2"], [35, 24, 32, 32])
        self.key(Key.Key_1)
        self.assertEqual(self.state.clip.video.stem, "video_face_1_part_1")

    def test_x_excludes_the_recording_until_pressed_again(self):
        self.click(50, 40)
        self.key(Key.Key_X)
        doc = tomllib.loads(self.list.read_text())
        marks = {Path(c["video"]).stem: c.get("selection") for c in doc["clip"]}
        self.assertEqual(marks["video_face_1_part_1"], "exclude")
        self.assertEqual(marks["video_face_1_part_2"], "exclude")
        self.assertIsNone(marks["video_face_2_part_1"])
        self.assertIsNone(_boxes(self.list)["video_face_1_part_1"])
        self.assertEqual(self.window.progress_label.text(), "0 / 2 placed, 1 excluded")
        self.assertEqual(self.window._items[self.state.key].text(2), "excluded")
        self.key(Key.Key_N)
        self.click(30, 30)
        self.key(Key.Key_A)  # Auto never boxes an excluded recording
        self.assertIsNone(_boxes(self.list)["video_face_1_part_1"])
        self.window.close()
        self.open()  # an excluded recording is still shown, so it can be used again
        self.assertIn(self.state.recordings[0].key, self.state.excluded)
        self.key(Key.Key_X)
        doc = tomllib.loads(self.list.read_text())
        self.assertFalse(any("selection" in c for c in doc["clip"]))

    def test_r_recentres_and_unplaces(self):
        self.click(20, 20)
        self.key(Key.Key_R)
        self.assertIsNone(_boxes(self.list)["video_face_1_part_1"])
        self.assertEqual(self.state.box, (34, 24, 32, 32))
        self.assertEqual(self.window.progress_label.text(), "0 / 3 placed")

    def test_the_target_size_carries_the_boxes_across(self):
        self.click(50, 40)
        self.window.width_edit.setText("50")
        self.window.height_edit.setText("40")
        self.window.apply_target()
        doc = tomllib.loads(self.list.read_text())
        self.assertEqual(doc["preprocess"]["target_size"], [50, 40])
        self.assertEqual(_boxes(self.list)["video_face_1_part_1"], [9, 4, 32, 32])
        self.window.set_divisor(1)
        doc = tomllib.loads(self.list.read_text())
        self.assertEqual(doc["preprocess"]["target_size"], list(NATIVE))

    def test_input_scale_puts_the_clip_on_its_own_frame(self):
        self.click(50, 40)
        self.window.scale_edit.setText("2")
        self.window.apply_input_scale()
        doc = tomllib.loads(self.list.read_text())
        frames = {Path(c["video"]).stem: c.get("frame") for c in doc["clip"]}
        width, height = doc["preprocess"]["target_size"]
        self.assertEqual(frames["video_face_1_part_1"], [2 * width, 2 * height])
        self.assertIsNone(frames["video_face_1_part_2"])
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_1_part_1"], [84, 64, 32, 32])
        self.assertEqual(boxes["video_face_1_part_2"], [34, 24, 32, 32])
        self.assertIn("its own: 2x", self.window.title.text())
        self.window.scale_edit.setText("1")
        self.window.apply_input_scale()
        doc = tomllib.loads(self.list.read_text())
        self.assertFalse(any("frame" in c for c in doc["clip"]))

    def test_typing_a_size_is_not_a_box_key(self):
        self.window.width_edit.setFocus()
        QTest.keyClicks(self.window.width_edit, "2")
        QTest.keyClick(self.window.width_edit, Key.Key_N)
        self.assertEqual(self.state.index, 0)
        self.assertEqual(self.state.part_index, 0)

    def test_the_tree_picks_a_recording(self):
        self.window.tree.setCurrentItem(
            self.window._items[self.state.recordings[2].key]
        )
        self.assertEqual(self.state.recording.label, "data/3")

    def test_a_matches_the_placed_box_on_the_other_recordings(self):
        y, x = np.mgrid[0 : NATIVE[1], 0 : NATIVE[0]]
        for stem, (cx, cy) in (
            ("video_face_1_part_1", (50, 40)),
            ("video_face_1_part_2", (50, 40)),
            ("video_face_2_part_1", (30, 30)),
            ("video_face_3_part_1", (70, 50)),
        ):
            blob = 200 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 6.0**2))
            video = (self.root / "data" / f"{stem}.mp4").resolve()
            np.save(frame_path(self.frames, video), (20 + blob).astype(np.uint8))
        self.window.close()
        self.open()
        self.key(Key.Key_A)  # nothing placed by hand: nothing to look for
        self.assertEqual(
            set(map(tuple, filter(None, _boxes(self.list).values()))), set()
        )
        self.click(50, 40)
        self.key(Key.Key_A)
        boxes = _boxes(self.list)
        self.assertEqual(boxes["video_face_2_part_1"], [14, 14, 32, 32])
        self.assertEqual(boxes["video_face_3_part_1"], [54, 34, 32, 32])
        self.assertEqual(self.window.progress_label.text(), "3 / 3 placed")
        second = self.state.recordings[1].key
        self.assertRegex(self.window._items[second].text(2), r"^match 0\.9\d|^match 1")

    def test_placed_boxes_resume(self):
        self.click(50, 40)
        self.window.close()
        self.open()
        self.assertEqual(self.state.progress(), (1, 3))
        self.assertEqual(self.state.box, (34, 24, 32, 32))
