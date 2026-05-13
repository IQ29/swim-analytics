import numpy as np
from typing import Dict, List, Tuple, Optional


class FormAnalyzer:
    '''Generate swimming improvement suggestions from pose landmarks.'''

    def __init__(self, arm_extension_threshold: float = 0.12,
                 asymmetry_threshold: float = 0.05,
                 head_position_threshold: float = 0.08):
        self.arm_extension_threshold = arm_extension_threshold
        self.asymmetry_threshold = asymmetry_threshold
        self.head_position_threshold = head_position_threshold

    def _arm_reach(self, landmarks: Dict, side: str) -> Optional[float]:
        '''Compute horizontal distance from shoulder to wrist.'''
        shoulder = landmarks.get(f"{side}_shoulder")
        wrist = landmarks.get(f"{side}_wrist")
        if not (shoulder and wrist) or min(shoulder[2], wrist[2]) < 0.5:
            return None
        return abs(wrist[0] - shoulder[0])

    def _arm_extension_symmetry(self, landmarks: Dict) -> Optional[str]:
        left = self._arm_reach(landmarks, "left")
        right = self._arm_reach(landmarks, "right")
        if left is None or right is None:
            return None
        diff = abs(left - right)
        if diff > self.asymmetry_threshold:
            shorter = "right" if right < left else "left"
            return f"{shorter} arm reaching shorter than other side"
        return None

    def _head_position_check(self, landmarks: Dict) -> Optional[str]:
        nose = landmarks.get("nose")
        l_shoulder = landmarks.get("left_shoulder")
        r_shoulder = landmarks.get("right_shoulder")
        if not all([nose, l_shoulder, r_shoulder]):
            return None
        if min(nose[2], l_shoulder[2], r_shoulder[2]) < 0.5:
            return None

        shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2
        head_offset = shoulder_y - nose[1]  # Positive = head above shoulders

        if abs(head_offset) > self.head_position_threshold:
            if head_offset < 0:
                return "head lifting too high — keep face down in water"
            else:
                return "head dropping too low — look slightly forward"
        return None

    def analyze_frame(self, landmarks: Dict) -> List[str]:
        '''Analyze single frame and return list of improvement suggestions.'''
        feedback = []

        # Check arm symmetry
        sym = self._arm_extension_symmetry(landmarks)
        if sym:
            feedback.append(sym)

        # Check head position
        head = self._head_position_check(landmarks)
        if head:
            feedback.append(head)

        return feedback
