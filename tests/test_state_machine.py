from shro_testapp.models import DetectorState, FallObservation
from shro_testapp.state_machine import FallStateMachine, LogicConfig


def obs(t, angle=8, ratio=0.45, hip=0.5, velocity=0.0, confidence=0.9):
    return FallObservation(t, True, confidence, angle, ratio, hip, velocity)


def test_short_horizontal_posture_is_rejected():
    logic = FallStateMachine(LogicConfig(confirm_seconds=0.75))
    logic.update(obs(0.0))
    logic.update(obs(0.1, 82, 1.5, 0.76, 0.7))
    decision = logic.update(obs(0.45, 82, 1.5, 0.76, 0.0))
    assert not decision.confirmed_now
    decision = logic.update(obs(0.5))
    assert decision.state == DetectorState.SAFE


def test_fall_confirms_once_after_persistence():
    logic = FallStateMachine(LogicConfig(confirm_seconds=0.6, cooldown_seconds=10))
    timeline = [
        obs(0.0),
        obs(0.1, 70, 1.2, 0.67, 0.9),
        obs(0.4, 84, 1.55, 0.77, 0.3),
        obs(0.75, 84, 1.55, 0.77, 0.0),
        obs(1.0, 84, 1.55, 0.77, 0.0),
    ]
    alerts = [logic.update(item).confirmed_now for item in timeline]
    assert sum(alerts) == 1
    assert logic.state == DetectorState.CONFIRMED


def test_low_confidence_pose_does_not_start_fall():
    logic = FallStateMachine(LogicConfig(minimum_pose_confidence=0.5))
    decision = logic.update(obs(0.0, 90, 2.0, 0.9, 1.0, confidence=0.2))
    assert decision.state == DetectorState.NO_POSE
