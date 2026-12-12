import argparse
import sys
import time
from collections import Counter, deque

import cv2
import mediapipe as mp

from chatbot import create_rag_chain, get_fallback_response
from slr import extract_features, load_model

LABEL_MAP = [chr(ord("A") + index) for index in range(26)] + [" ", "<"]


def capture_sign_language_input(model, camera_index=0):
    """Capture a stable sequence of signed letters and return it when q is pressed."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened() and sys.platform == "win32":
        camera.release()
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open webcam {camera_index}.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    text_output = ""
    predictions = deque(maxlen=10)
    last_accepted_at = time.monotonic()
    cooldown_period = 1.0
    awaiting_hand_release = False

    print("Sign your message. Press 'q' to send, 'c' to clear, or Esc to quit.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Failed to capture a frame from the webcam.")

            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cv2.rectangle(frame, (10, 10), (630, 50), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Text: {text_output}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                    mp.solutions.drawing_styles.get_default_hand_connections_style(),
                )
                features = extract_features(hand_landmarks)
                class_id = int(model.predict([features])[0])
                if not 0 <= class_id < len(LABEL_MAP):
                    raise ValueError(f"ASL model returned unknown class {class_id}.")
                sign = LABEL_MAP[class_id]
                confidence = 0.0
                if hasattr(model, "predict_proba"):
                    class_index = list(model.classes_).index(class_id)
                    confidence = float(model.predict_proba([features])[0][class_index])
                cv2.putText(
                    frame,
                    f"Predicted: {sign or 'SPACE'} ({confidence:.2f})",
                    (15, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                if not awaiting_hand_release:
                    predictions.append(sign)
                    if time.monotonic() - last_accepted_at >= cooldown_period:
                        most_common, count = Counter(predictions).most_common(1)[0]
                        if count / len(predictions) > 0.6:
                            if most_common == "<":
                                text_output = text_output[:-1]
                            else:
                                text_output += most_common
                            predictions.clear()
                            last_accepted_at = time.monotonic()
                            awaiting_hand_release = True
                            cv2.putText(
                                frame,
                                "ACCEPTED - release hand for next sign",
                                (15, 115),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2,
                            )
            else:
                predictions.clear()
                awaiting_hand_release = False

            cv2.putText(
                frame,
                "q: send | c: clear | Esc: quit",
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )
            cv2.imshow("GestureConnect", frame)
            key = cv2.waitKey(3) & 0xFF
            if key == ord("q"):
                return text_output
            if key == ord("c"):
                text_output = ""
                predictions.clear()
                awaiting_hand_release = False
            if key == 27:
                return None
    finally:
        hands.close()
        camera.release()
        cv2.destroyAllWindows()


def run_sign_language_chatbot(camera_index=0):
    model = load_model()
    rag_chain = create_rag_chain()
    print("\n===== GestureConnect: Sign Language Chatbot =====")
    print("Bot: Hello! Sign a question, then press q to send it.")

    while True:
        user_message = capture_sign_language_input(model, camera_index)
        if user_message is None or not user_message.strip():
            break
        print(f"\nYou signed: {user_message}")
        answer = rag_chain.invoke(user_message)
        if not answer or not answer.strip():
            answer = get_fallback_response()
        print(f"\nBot: {answer}\n")

    print("Thank you for using GestureConnect.")


def main():
    parser = argparse.ArgumentParser(
        description="Use ASL letter recognition to ask the local RAG chatbot."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    args = parser.parse_args()
    run_sign_language_chatbot(camera_index=args.camera)


if __name__ == "__main__":
    main()
