import os
import cv2
import face_recognition

# --- 설정 ---
# 1. 분할할 원본 이미지가 담긴 폴더
INPUT_DIR = 'source_images'

# 2. 최종적으로 잘라낸 얼굴 이미지를 저장할 폴더
OUTPUT_DIR = 'processed_data'

# 3. 이미지 속 캐릭터 순서 (왼쪽->오른쪽, 위->아래)
#    - 사용자가 알려주신 '영수, 영호, 영식, 영철, 정수, 종수' 순서에 맞췄습니다.
CHARACTER_NAMES = ['영수', '영호', '영식', '영철', '정수', '종수']

# 4. 얼굴 영역을 얼마나 확장할지 (padding)
PADDING = 40

# --- 메인 실행 로직 ---
def process_images():
    if not os.path.exists(INPUT_DIR):
        print(f"'{INPUT_DIR}' 폴더를 찾을 수 없습니다. 폴더를 생성하고 이미지를 넣어주세요.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in CHARACTER_NAMES:
        os.makedirs(os.path.join(OUTPUT_DIR, name), exist_ok=True)

    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for image_name in image_files:
        print(f"--- '{image_name}' 파일 처리 중 ---")
        image_path = os.path.join(INPUT_DIR, image_name)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"    ⚠️ 이미지를 불러올 수 없습니다. 건너뜁니다.")
            continue

        height, width, _ = image.shape
        cell_width = width // 3
        cell_height = height // 2

        for i in range(6):
            character_name = CHARACTER_NAMES[i]
            
            # 1. 이미지를 6개의 셀로 분할
            row = i // 3  # 0 or 1
            col = i % 3   # 0, 1, or 2
            
            x_start, y_start = col * cell_width, row * cell_height
            x_end, y_end = x_start + cell_width, y_start + cell_height
            
            sub_image = image[y_start:y_end, x_start:x_end]
            
            # 2. 분할된 셀 안에서 얼굴 찾기
            rgb_sub_image = cv2.cvtColor(sub_image, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_sub_image)

            if face_locations:
                top, right, bottom, left = face_locations[0]
                
                # 패딩 적용
                top = max(0, top - PADDING)
                left = max(0, left - PADDING)
                bottom = min(sub_image.shape[0], bottom + PADDING)
                right = min(sub_image.shape[1], right + PADDING)
                
                # 얼굴 부분만 최종적으로 잘라내기
                cropped_face = sub_image[top:bottom, left:right]

                # 3. 올바른 이름으로 저장
                # 파일명 예시: 1기_영수.jpg
                base_name = os.path.splitext(image_name)[0]
                output_filename = f"{base_name}_{character_name}.jpg"
                output_path = os.path.join(OUTPUT_DIR, character_name, output_filename)
                
                cv2.imwrite(output_path, cropped_face)
                print(f"    ✅ '{character_name}'의 얼굴을 찾아 저장했습니다: {output_filename}")
            else:
                print(f"    ⚠️ '{character_name}'의 얼굴을 셀에서 찾지 못했습니다.")

if __name__ == '__main__':
    process_images()
    print("\n🎉 모든 이미지 처리가 완료되었습니다!")