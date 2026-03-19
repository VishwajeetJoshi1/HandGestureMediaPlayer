import cv2
import mediapipe as mp
import pyautogui
import time

class GestureController:
    def __init__(self):
        # Setup webcam
        self.video_capture = cv2.VideoCapture(0)
        # Configure MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hand_processor = self.mp_hands.Hands(max_num_hands=1)
        # Initialize control variables
        self.previous_count = -1
        self.gesture_start = False
        self.start_timestamp = 0

    def calculate_raised_fingers(self, hand_landmarks):
        """Determine the number of extended fingers based on landmark positions"""
        finger_count = 0
        base_threshold = (hand_landmarks.landmark[0].y * 100 - 
                         hand_landmarks.landmark[9].y * 100) / 2

        # Check finger extensions
        finger_checks = [
            (5, 8),   # Index finger
            (9, 12),  # Middle finger
            (13, 16), # Ring finger
            (17, 20)  # Pinky finger
        ]
        
        for base, tip in finger_checks:
            if (hand_landmarks.landmark[base].y * 100 - 
                hand_landmarks.landmark[tip].y * 100) > base_threshold:
                finger_count += 1

        # Check thumb
        if (hand_landmarks.landmark[5].x * 100 - 
            hand_landmarks.landmark[4].x * 100) > 6:
            finger_count += 1

        return finger_count

    def execute_media_control(self, finger_count):
        """Execute media controls based on finger count"""
        actions = {
            1: "right",
            2: "up",
            3: "down",
            4: "left",
            5: "space"
        }
        if finger_count in actions:
            pyautogui.press(actions[finger_count])

    def process_frame(self):
        """Process video frames and handle gesture controls"""
        while True:
            success, frame = self.video_capture.read()
            if not success:
                break

            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            current_time = time.time()

            # Convert frame to RGB for MediaPipe processing
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hand_processor.process(rgb_frame)

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                fingers = self.calculate_raised_fingers(hand)

                # Handle gesture timing and execution
                if fingers != self.previous_count:
                    if not self.gesture_start:
                        self.start_timestamp = current_time
                        self.gesture_start = True
                    elif (current_time - self.start_timestamp) > 0.2:
                        self.execute_media_control(fingers)
                        self.previous_count = fingers
                        self.gesture_start = False

                # Render hand landmarks
                self.mp_draw.draw_landmarks(frame, hand, 
                                          self.mp_hands.HAND_CONNECTIONS)

            # Display processed frame
            cv2.imshow("Gesture Control", frame)

            # Check for ESC key to exit
            if cv2.waitKey(1) & 0xFF == 27:
                break

    def cleanup(self):
        """Release resources"""
        self.video_capture.release()
        cv2.destroyAllWindows()

def main():
    controller = GestureController()
    try:
        controller.process_frame()
    finally:
        controller.cleanup()

if __name__ == "__main__":
    main()