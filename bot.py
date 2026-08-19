import asyncio
import cv2
import mediapipe as mp
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton, BufferedInputFile
import tempfile
import os
import logging
import math

TOKEN = "8647906512:AAHPVvu8ob5Wh-C5lO0ZOtFjbEmg0jYxGnM"

logging.basicConfig(level=logging.INFO)

dp = Dispatcher()

# --- КЛАВИАТУРА ---
main_keyboard = ReplyKeyboardMarkup(
    keyboard=[
        [
            KeyboardButton(text="📊 Обычный режим"),
            KeyboardButton(text="🔬 Глубокий анализ"),
            KeyboardButton(text="🧑 Выбрать пол")
        ]
    ],
    resize_keyboard=True
)

# --- MEDIAPIPE (с защитой) ---
MODEL_PATH = os.path.join("models", "face_landmarker.task")

if os.path.exists(MODEL_PATH):
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )
else:
    options = None
    logging.warning("⚠️ Файл face_landmarker.task не найден в папке models! Бот не сможет сканировать лица.")

MODE_NORMAL = "normal"
MODE_DEEP = "deep"
GENDER_MALE = "male"
GENDER_FEMALE = "female"

user_modes = {}
user_genders = {} # Храним пол пользователя
user_attempts = {}

def distance(p1, p2):
    try:
        if p1 is None or p2 is None:
            return 0.001
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)
    except:
        return 0.001

def safe_div(a, b, default=0.5):
    try:
        if b is None or b == 0:
            return default
        if isinstance(b, (int, float)) and (b == 0 or b == 0.0):
            return default
        if a is None:
            return default
        result = a / b
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except:
        return default

def get_face_metrics(face_landmarks):
    try:
        def get_point(idx):
            try:
                return face_landmarks[idx]
            except:
                return None
        
        points_needed = [33, 263, 133, 362, 468, 473, 1, 152, 149, 356, 0, 14, 61, 291, 
                         117, 352, 10, 46, 276, 130, 359, 132, 361, 64, 294, 116, 345]
        
        for idx in points_needed:
            if get_point(idx) is None:
                return None
        
        left_eye_outer = get_point(33)
        right_eye_outer = get_point(263)
        left_eye_inner = get_point(133)
        right_eye_inner = get_point(362)
        left_eye_center = get_point(468)
        right_eye_center = get_point(473)
        nose_tip = get_point(1)
        chin = get_point(152)
        chin_left = get_point(149)
        chin_right = get_point(356)
        lip_upper = get_point(0)
        lip_lower = get_point(14)
        left_mouth = get_point(61)
        right_mouth = get_point(291)
        left_cheek = get_point(117)
        right_cheek = get_point(352)
        forehead_center = get_point(10)
        left_eyebrow = get_point(46)
        right_eyebrow = get_point(276)
        left_jaw_angle = get_point(130)
        right_jaw_angle = get_point(359)
        left_jaw = get_point(132)
        right_jaw = get_point(361)
        nose_left = get_point(64)
        nose_right = get_point(294)
        left_cheekbone = get_point(116)
        right_cheekbone = get_point(345)
        
        eye_distance = distance(left_eye_outer, right_eye_outer) or 0.001
        nose_to_chin = distance(nose_tip, chin) or 0.001
        face_width = distance(left_cheek, right_cheek) or 0.001
        face_height = distance(forehead_center, chin) or 0.001
        mouth_width = distance(left_mouth, right_mouth) or 0.001
        lip_height = distance(lip_upper, lip_lower) or 0.001
        eye_width_left = distance(left_eye_outer, left_eye_inner) or 0.001
        eye_width_right = distance(right_eye_outer, right_eye_inner) or 0.001
        eye_to_nose_left = distance(left_eye_center, nose_tip) or 0.001
        eye_to_nose_right = distance(right_eye_center, nose_tip) or 0.001
        eyebrow_distance = distance(left_eyebrow, right_eyebrow) or 0.001
        nose_width = distance(nose_left, nose_right) or 0.001
        cheekbone_width = distance(left_cheekbone, right_cheekbone) or 0.001
        jaw_width_angle = distance(left_jaw_angle, right_jaw_angle) or 0.001
        jaw_width_main = distance(left_jaw, right_jaw) or 0.001
        jaw_width = (jaw_width_angle + jaw_width_main) / 2 or 0.001
        chin_width = distance(chin_left, chin_right) or 0.001
        chin_height = distance(nose_tip, chin) or 0.001
        
        face_ratio = safe_div(face_width, face_height, 0.7)
        eye_spacing_ratio = safe_div(eye_distance, face_width, 0.45)
        nose_ratio = safe_div(nose_to_chin, eye_distance, 0.75)
        eye_symmetry = 1 - safe_div(abs(eye_width_left - eye_width_right), max(eye_width_left, eye_width_right, 0.001), 0.5)
        nose_symmetry = 1 - safe_div(abs(eye_to_nose_left - eye_to_nose_right), max(eye_to_nose_left, eye_to_nose_right, 0.001), 0.5)
        jaw_ratio = safe_div(jaw_width, face_width, 0.6)
        jaw_to_cheekbone = safe_div(jaw_width, cheekbone_width, 0.7)
        brow_ratio = safe_div(eyebrow_distance, face_width, 0.7)
        nose_width_ratio = safe_div(nose_width, face_width, 0.25)
        chin_width_ratio = safe_div(chin_width, face_width, 0.35)
        chin_height_ratio = safe_div(chin_height, face_height, 0.35)
        mouth_to_eye = safe_div(mouth_width, eye_distance, 0.5)
        lip_to_mouth = safe_div(lip_height, mouth_width, 0.2)
        mouth_to_face = safe_div(mouth_width, face_width, 0.35)
        
        face_ratio = max(0.3, min(1.5, face_ratio))
        eye_spacing_ratio = max(0.2, min(0.8, eye_spacing_ratio))
        nose_ratio = max(0.3, min(1.5, nose_ratio))
        eye_symmetry = max(0, min(1, eye_symmetry))
        nose_symmetry = max(0, min(1, nose_symmetry))
        jaw_ratio = max(0.3, min(1.2, jaw_ratio))
        jaw_to_cheekbone = max(0.4, min(1.3, jaw_to_cheekbone))
        brow_ratio = max(0.2, min(1.2, brow_ratio))
        nose_width_ratio = max(0.1, min(0.6, nose_width_ratio))
        chin_width_ratio = max(0.2, min(0.8, chin_width_ratio))
        chin_height_ratio = max(0.2, min(0.6, chin_height_ratio))
        mouth_to_eye = max(0.3, min(0.9, mouth_to_eye))
        lip_to_mouth = max(0.1, min(0.5, lip_to_mouth))
        mouth_to_face = max(0.2, min(0.6, mouth_to_face))
        
        return {
            'face_ratio': face_ratio,
            'eye_spacing_ratio': eye_spacing_ratio,
            'nose_ratio': nose_ratio,
            'eye_symmetry': eye_symmetry,
            'nose_symmetry': nose_symmetry,
            'jaw_ratio': jaw_ratio,
            'jaw_to_cheekbone': jaw_to_cheekbone,
            'brow_ratio': brow_ratio,
            'nose_width_ratio': nose_width_ratio,
            'chin_width': chin_width_ratio,
            'chin_height': chin_height_ratio,
            'mouth_width': mouth_to_eye,
            'lip_height': lip_to_mouth,
            'mouth_to_face': mouth_to_face
        }
    except Exception as e:
        logging.error(f"Error in get_face_metrics: {e}")
        return None

def calculate_psl(metrics):
    try:
        ideals = {
            'face_ratio': 0.72, 'eye_spacing_ratio': 0.46, 'nose_ratio': 0.75,
            'eye_symmetry': 1.0, 'nose_symmetry': 1.0, 'jaw_ratio': 0.65,
            'jaw_to_cheekbone': 0.75, 'brow_ratio': 0.75, 'nose_width_ratio': 0.25,
            'chin_width': 0.35, 'chin_height': 0.35, 'mouth_width': 0.55,
            'lip_height': 0.25, 'mouth_to_face': 0.35
        }
        
        detailed_scores = {}
        
        for key, ideal in ideals.items():
            value = metrics.get(key, 0.5)
            if key in ['eye_symmetry', 'nose_symmetry']:
                deviation = max(0, min(1, 1 - value))
            else:
                if ideal > 0:
                    deviation = min(1, abs(value - ideal) / ideal)
                else:
                    deviation = 1 if value != 0 else 0
            param_score = 8 * (1 - deviation)
            param_score = max(0, min(8, param_score))
            detailed_scores[key] = round(param_score, 1)
        
        detailed_scores['jaw_final'] = round((detailed_scores['jaw_ratio'] + detailed_scores['jaw_to_cheekbone']) / 2, 1)
        detailed_scores['mouth_final'] = round((detailed_scores['mouth_width'] + detailed_scores['lip_height'] + detailed_scores['mouth_to_face']) / 3, 1)
        detailed_scores['chin_final'] = round((detailed_scores['chin_width'] + detailed_scores['chin_height']) / 2, 1)
        
        main_features = [
            detailed_scores['face_ratio'], detailed_scores['eye_spacing_ratio'], 
            detailed_scores['nose_ratio'], detailed_scores['eye_symmetry'],
            detailed_scores['nose_symmetry'], detailed_scores['jaw_final'],
            detailed_scores['brow_ratio'], detailed_scores['nose_width_ratio'],
            detailed_scores['chin_final'], detailed_scores['mouth_final']
        ]
        
        # Самое главное правило правдивой оценки:
        # Мы убираем САМУЮ НИЗКУЮ оценку (чтобы глюки камеры не ломали правду),
        # а затем считаем СРЕДНЕЕ из оставшихся.
        main_features.remove(min(main_features))
        psl = sum(main_features) / len(main_features)
        psl = max(0, min(8, psl))
        psl = round(psl, 1)
        
        return psl, detailed_scores
    except Exception as e:
        logging.error(f"Error in calculate_psl: {e}")
        return 3.0, {}

def get_stars(score):
    try:
        stars = (score / 8) * 10
        return max(0, min(10, round(stars, 1)))
    except:
        return 5.0

def get_star_display(stars):
    try:
        full = int(stars)
        half = 1 if (stars - full) >= 0.5 else 0
        empty = 10 - full - half
        return "⭐" * full + "✨" * half + "☆" * empty
    except:
        return "⭐⭐⭐⭐⭐☆☆☆☆☆"

# =================================================================
# 🔥 ПРАВДИВАЯ БАЗА ДАННЫХ ЭТАЛОНОВ (Математические эталоны)
# =================================================================
FACE_DATABASE = {
    "true_adam": {
        "name": "👑 True Adam (Идеал)",
        "desc": "Идеальная симметрия, сильная квадратная челюсть, правильное расстояние между глазами.",
        "gender": GENDER_MALE,
        "math_limits": {
            "face_ratio_min": 0.70, "face_ratio_max": 0.74,
            "jaw_ratio_min": 0.65, "jaw_ratio_max": 0.75,
            "eye_spacing_min": 0.44, "eye_spacing_max": 0.48
        }
    },
    "chad": {
        "name": "🔥 Chad",
        "desc": "Отличные пропорции. Сильная челюсть и хорошая симметрия.",
        "gender": GENDER_MALE,
        "math_limits": {
            "face_ratio_min": 0.68, "face_ratio_max": 0.75,
            "jaw_ratio_min": 0.60, "jaw_ratio_max": 0.70,
            "eye_spacing_min": 0.42, "eye_spacing_max": 0.50
        }
    },
    "htn": {
        "name": "⭐ HTN (Выше среднего)",
        "desc": "Хорошие пропорции, часто встречаются у моделей.",
        "gender": GENDER_MALE,
        "math_limits": {
            "face_ratio_min": 0.65, "face_ratio_max": 0.78,
            "jaw_ratio_min": 0.55, "jaw_ratio_max": 0.65,
            "eye_spacing_min": 0.40, "eye_spacing_max": 0.52
        }
    },
    "mtn": {
        "name": "📊 MTN (Средний)",
        "desc": "Стандартные пропорции, обычный человек.",
        "gender": GENDER_MALE,
        "math_limits": {
            "face_ratio_min": 0.60, "face_ratio_max": 0.80,
            "jaw_ratio_min": 0.45, "jaw_ratio_max": 0.55,
            "eye_spacing_min": 0.38, "eye_spacing_max": 0.55
        }
    },
    "ltn_sub5": {
        "name": "⚠️ sub5 / LTN",
        "desc": "Заметные отклонения от идеала.",
        "gender": GENDER_MALE,
        "math_limits": {
            "face_ratio_min": 0.0, "face_ratio_max": 0.60,
            "jaw_ratio_min": 0.0, "jaw_ratio_max": 0.45,
            "eye_spacing_min": 0.0, "eye_spacing_max": 0.38
        }
    },
    "stacy": {
        "name": "⭐ Stacy",
        "desc": "Идеальные женские пропорции. Выдающаяся красота.",
        "gender": GENDER_FEMALE,
        "math_limits": {
            "face_ratio_min": 0.65, "face_ratio_max": 0.72,
            "jaw_ratio_min": 0.50, "jaw_ratio_max": 0.60,
            "eye_spacing_min": 0.44, "eye_spacing_max": 0.48
        }
    },
    "htb": {
        "name": "🌹 HTB",
        "desc": "Очень привлекательная девушка. Отличные пропорции.",
        "gender": GENDER_FEMALE,
        "math_limits": {
            "face_ratio_min": 0.62, "face_ratio_max": 0.75,
            "jaw_ratio_min": 0.45, "jaw_ratio_max": 0.55,
            "eye_spacing_min": 0.40, "eye_spacing_max": 0.52
        }
    }
}

def find_face_type(gender, metrics):
    """Сравнивает замеры с ПРАВДИВОЙ БАЗОЙ"""
    try:
        # Извлекаем данные из замеров
        face_r = metrics.get('face_ratio', 0.5)
        jaw_r = metrics.get('jaw_ratio', 0.5)
        eye_r = metrics.get('eye_spacing_ratio', 0.45)
        
        best_match = "Не определен"
        highest_score = 0
        
        for key, data in FACE_DATABASE.items():
            if data['gender'] != gender:
                continue
                
            limits = data['math_limits']
            current_score = 0
            
            # Проверяем, попадает ли лицо в математические рамки эталона
            if limits['face_ratio_min'] <= face_r <= limits['face_ratio_max']:
                current_score += 1
            if limits['jaw_ratio_min'] <= jaw_r <= limits['jaw_ratio_max']:
                current_score += 1
            if limits['eye_spacing_min'] <= eye_r <= limits['eye_spacing_max']:
                current_score += 1
                
            if current_score > highest_score:
                highest_score = current_score
                best_match = key
                
        return best_match
    except:
        return None

# =================================================================
# 🔥 ТАБЛИЦА РАНГОВ ДЛЯ МУЖЧИН И ЖЕНЩИН
# =================================================================
def get_psl_rank(score, gender):
    try:
        if gender == GENDER_MALE:
            if score >= 8.0:   return "👑 True Adam"
            elif score >= 7.5: return "🔥 Chad"
            elif score >= 6.8: return "⚡ Chadlite"
            elif score >= 6.0: return "⭐ HTN"
            elif score >= 5.0: return "📊 MTN"
            elif score >= 4.0: return "📉 LTN"
            elif score >= 3.0: return "⚠️ sub5"
            else:              return "⚠️ sub3"
        else:
            if score >= 8.0:   return "👑 True Eve"
            elif score >= 7.5: return "⭐ Stacy"
            elif score >= 6.8: return "🌹 HTB"
            elif score >= 6.0: return "🌸 MTB"
            elif score >= 5.0: return "💮 LTB"
            elif score >= 4.0: return "⚠️ sub 5"
            else:              return "⚠️ sub 3"
    except:
        return "📊 MTN"

# =================================================================
# 🔥 ПОТЕНЦИАЛ
# =================================================================
def calculate_potential(psl, detailed_scores, gender):
    try:
        main_keys = ['face_ratio', 'eye_spacing_ratio', 'nose_ratio', 'eye_symmetry', 
                     'nose_symmetry', 'jaw_final', 'brow_ratio', 'nose_width_ratio', 
                     'chin_final', 'mouth_final']
        
        scores = []
        for key in main_keys:
            if key in detailed_scores:
                scores.append(detailed_scores[key])
        
        if not scores: return "📊 MTN", "Средний уровень"
        
        min_score = min(scores)
        temp_scores = scores.copy()
        temp_scores.remove(min_score)
        avg_score = sum(temp_scores) / len(temp_scores)
        
        if gender == GENDER_MALE:
            r_adam, r_chad, r_chadlite, r_htn, r_mtn = "👑 True Adam", "🔥 Chad", "⚡ Chadlite", "⭐ HTN", "📊 MTN"
        else:
            r_adam, r_chad, r_chadlite, r_htn, r_mtn = "👑 True Eve", "⭐ Stacy", "🌹 HTB", "🌸 MTB", "💮 LTB"

        if avg_score >= 7.5:
            return r_adam, f"Твоя база очень сильна ({round(avg_score, 1)}/8)! Осталось лишь подтянуть мелкие детали для идеала."
        elif avg_score >= 7.0:
            return r_chad, f"Твоя база уже на высоком уровне ({round(avg_score, 1)}/8)! Немного шлифовки, и ты войдешь в элиту!"
        elif avg_score >= 6.5:
            return r_chadlite, f"У тебя отличная база ({round(avg_score, 1)}/8). Доработай слабые зоны, и станешь {r_chadlite}!"
        elif avg_score >= 6.0:
            return r_htn, f"Твоя база хороша. Подтяни слабые зоны, чтобы закрепиться на {r_htn}."
        elif avg_score >= 5.0:
            return r_mtn, f"У тебя есть куда расти. Начни с подтягивания слабых зон."
        else:
            return "📈 Есть куда расти", f"Низкий общий уровень. Работай над всеми параметрами."

    except:
        return "📊 MTN", "Средний уровень"

# =================================================================
# 🔥 ФОРМАТИРОВАНИЕ
# =================================================================
def format_normal_response(psl, detailed_scores, rank, gender, face_type_id):
    try:
        stars = get_stars(psl)
        star_display = get_star_display(stars)

        name_map = {
            'eye_symmetry': ('👁', 'Глаза'),
            'eye_spacing_ratio': ('👁', 'Глаза'),
            'nose_symmetry': ('👃', 'Нос'),
            'nose_ratio': ('👃', 'Нос'),
            'nose_width_ratio': ('👃', 'Нос'),
            'brow_ratio': ('🪶', 'Брови'),
            'jaw_final': ('🗿', 'Челюсть'),
            'chin_final': ('🗿', 'Подбородок'),
            'face_ratio': ('📐', 'Пропорции лица'),
            'mouth_final': ('👄', 'Губы')
        }

        lines = []
        for key, val in detailed_scores.items():
            if key in name_map:
                emoji, name = name_map[key]
                if name == "Глаза" and key != 'eye_symmetry': continue
                if name == "Нос" and key != 'nose_symmetry': continue
                
                if key in ['jaw_final', 'chin_final', 'mouth_final', 'face_ratio']:
                    p_stars = (val / 8) * 10
                    lines.append(f"{emoji} {name}: {round(p_stars, 1)}/10")
                elif key in ['eye_symmetry', 'nose_symmetry']:
                    p_stars = (val / 8) * 10
                    if key == 'eye_symmetry': 
                        lines.append(f"{emoji} Симметрия: {round(p_stars, 1)}/10")

        response = f"⭐️ **PSL SCANNER v2.0**\n\n"
        response += f"📊 **ОБЩИЙ БАЛЛ (PSL): {psl}/8**\n"
        response += f"{star_display}\n\n"
        
        if face_type_id and face_type_id in FACE_DATABASE:
            ft = FACE_DATABASE[face_type_id]
            response += f"🧬 Типаж: {ft['name']}\n"
            response += f"└ {ft['desc']}\n\n"

        response += f"━━━━━━━━━━━━━━━━━\n"
        for line in lines:
            response += line + "\n"
        response += f"━━━━━━━━━━━━━━━━━\n\n"
        
        response += f"🏆 Ранг: {rank}\n\n"
        
        potential_rank, potential_desc = calculate_potential(psl, detailed_scores, gender)
        response += f"📈 ПОТЕНЦИАЛ:\n{potential_desc}\n\n🎯 Достижимый ранг: {potential_rank}"
        
        return response
    except Exception as e:
        logging.error(f"Error in format_normal_response: {e}")
        return f"⭐️ PSL SCANNER v2.0\n\nОшибка формирования ответа."

def format_deep_response(psl, detailed_scores, rank, gender, face_type_id):
    try:
        stars = get_stars(psl)
        star_display = get_star_display(stars)

        name_map = {
            'eye_symmetry': ('👁', 'Глаза', 'Симметрия'),
            'eye_spacing_ratio': ('👁', 'Глаза', 'Расстояние'),
            'nose_symmetry': ('👃', 'Нос', 'Симметрия'),
            'nose_ratio': ('👃', 'Нос', 'Пропорции'),
            'nose_width_ratio': ('👃', 'Нос', 'Ширина'),
            'brow_ratio': ('🪶', 'Брови', 'Положение'),
            'jaw_final': ('🗿', 'Челюсть', 'Форма'),
            'chin_final': ('🗿', 'Подбородок', 'Форма'),
            'face_ratio': ('📐', 'Пропорции лица', 'Соотношение'),
            'mouth_final': ('👄', 'Губы', 'Форма')
        }

        lines = []
        for key, val in detailed_scores.items():
            if key in name_map:
                emoji, cat, detail = name_map[key]
                if cat == "Глаза" and key != 'eye_symmetry': continue
                if cat == "Нос" and key != 'nose_symmetry': continue
                
                if key in ['jaw_final', 'chin_final', 'mouth_final', 'face_ratio']:
                    p_stars = (val / 8) * 10
                    lines.append(f"{emoji} {cat} ({detail}): {round(p_stars, 1)}/10")
                elif key in ['eye_symmetry', 'nose_symmetry']:
                    p_stars = (val / 8) * 10
                    if key == 'eye_symmetry':
                        lines.append(f"{emoji} Симметрия (Глаза): {round(p_stars, 1)}/10")

        response = f"⭐️ **PSL SCANNER v2.0**\n\n"
        response += f"📊 **ОБЩИЙ БАЛЛ (PSL): {psl}/8**\n"
        response += f"{star_display}\n\n"
        
        if face_type_id and face_type_id in FACE_DATABASE:
            ft = FACE_DATABASE[face_type_id]
            response += f"🧬 Типаж: {ft['name']}\n"
            response += f"└ {ft['desc']}\n\n"

        response += f"━━━━━━━━━━━━━━━━━\n"
        for line in lines:
            response += line + "\n"
        response += f"━━━━━━━━━━━━━━━━━\n\n"
        
        response += f"🏆 Ранг: {rank}\n\n"
        
        potential_rank, potential_desc = calculate_potential(psl, detailed_scores, gender)
        response += f"📈 ПОТЕНЦИАЛ:\n{potential_desc}\n\n🎯 Достижимый ранг: {potential_rank}"
        
        return response
    except Exception as e:
        logging.error(f"Error in format_deep_response: {e}")
        return f"⭐️ PSL SCANNER v2.0\n\nОшибка формирования ответа."

def draw_landmarks_and_return_image(image_path):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            detection_result = landmarker.detect(mp_image)
            
            if not detection_result.face_landmarks:
                return None
            
            landmarks = detection_result.face_landmarks[0]
            h, w, _ = image.shape
            
            left_eye_outer = landmarks[33]
            right_eye_outer = landmarks[263]
            left_mouth = landmarks[61]
            right_mouth = landmarks[291]
            nose_bridge = landmarks[168]
            chin = landmarks[152]
            
            cv2.line(image, (int(left_eye_outer.x * w), int(left_eye_outer.y * h)), (int(right_eye_outer.x * w), int(right_eye_outer.y * h)), (255, 255, 255), 2)
            cv2.line(image, (int(left_mouth.x * w), int(left_mouth.y * h)), (int(right_mouth.x * w), int(right_mouth.y * h)), (255, 255, 255), 2)
            cv2.line(image, (int(nose_bridge.x * w), int(nose_bridge.y * h)), (int(chin.x * w), int(chin.y * h)), (255, 255, 255), 2)
            
            def draw_point(idx, color=(0, 255, 255)):
                p = landmarks[idx]
                cv2.circle(image, (int(p.x * w), int(p.y * h)), 3, color, -1)

            draw_point(33); draw_point(133); draw_point(263); draw_point(362)
            draw_point(46); draw_point(52); draw_point(53)
            draw_point(276); draw_point(282); draw_point(283)
            draw_point(168); draw_point(1); draw_point(64); draw_point(294)
            draw_point(61); draw_point(291); draw_point(0); draw_point(14); draw_point(37); draw_point(308)
            draw_point(130); draw_point(359); draw_point(152); draw_point(116); draw_point(345)
            
            _, buffer = cv2.imencode('.jpg', image)
            return buffer.tobytes()
    except Exception as e:
        logging.error(f"Error drawing landmarks: {e}")
        return None

def analyze_face_from_image(image_path):
    try:
        if options is None:
            return None, None, None
            
        image = cv2.imread(image_path)
        if image is None:
            return None, None, None
        
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            detection_result = landmarker.detect(mp_image)
            
            if not detection_result.face_landmarks:
                return None, None, None
            
            face_landmarks = detection_result.face_landmarks[0]
            metrics = get_face_metrics(face_landmarks)
            
            if metrics is None:
                return None, None, None
            
            psl_score, detailed_scores = calculate_psl(metrics)
            return psl_score, detailed_scores, metrics
    except Exception as e:
        logging.error(f"Error in analyze_face_from_image: {e}")
        return None, None, None

def analyze_face_from_video(video_path):
    try:
        if options is None:
            return None, None, None
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, None, None
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            return None, None, None
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            cv2.imwrite(tmp.name, frame)
            tmp_path = tmp.name
        
        result, scores, metrics = analyze_face_from_image(tmp_path)
        os.unlink(tmp_path)
        
        return result, scores, metrics
    except Exception as e:
        logging.error(f"Error in analyze_face_from_video: {e}")
        return None, None, None

def get_photo_tips():
    return (
        "📸 Важно для точной оценки!\n"
        "Чтобы я корректно распознал лицо, соблюдай эти правила:\n"
        "☀️ Обеспечь хорошее освещение (избегай теней).\n"
        "👀 Смотри прямо в камеру (анфас).\n"
        "📷 Держи телефон прямо (не снизу и не сверху).\n"
        "🚫 Убери волосы и очки с лица, если они мешают.\n\n"
        "👇 Теперь отправляй фото!"
    )

def get_error_message(attempts=0):
    messages = [
        ("😕 Лицо не распознано.\n\nПопробуй:\n📸 Сделай фото анфас\n☀️ Хорошее освещение\n👓 Сними очки"),
        ("😕 Снова не вижу лицо.\n\nПопробуй:\n📷 Крупный план\n🚫 Не поворачивай голову\n💡 Включи свет"),
        ("😕 Не получается распознать.\n\n🎥 Отправь кружок (видеосообщение)\n📸 Проверь, что лицо не размыто")
    ]
    if attempts < len(messages):
        return messages[attempts]
    return messages[-1]

def get_welcome_message():
    return (
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n   ⭐ PSL SCANNER v2.0 ⭐\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "👋 Привет! Я — PSL Analyzer\n"
        "Я анализирую лица по 468 точкам и ставлю ранги (мужские/женские).\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n   📊 Шкала PSL (0-8)\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "👑 True Adam / Eve  (8.0+)\n🔥 Chad / Stacy       (7.5-8.0)\n"
        "⚡ Chadlite / HTB   (6.8-7.5)\n⭐ HTN / MTB          (6.0-6.8)\n"
        "📊 MTN / LTB        (5.0-6.0)\n📉 LTN / sub 5        (4.0-5.0)\n"
        "⚠️ sub5 / sub 3     (3.0-4.0)\n⚠️ sub3               (0.0-3.0)\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n🚀 Выбери режим ниже! 📊 Обычный или 🔬 Глубокий анализ"
    )

@dp.message(CommandStart())
async def start(message: Message):
    user_id = message.from_user.id
    user_modes[user_id] = MODE_NORMAL
    user_genders[user_id] = GENDER_MALE # По умолчанию мужской
    user_attempts[user_id] = 0
    await message.answer(get_welcome_message(), reply_markup=main_keyboard)

@dp.message(F.text == "📊 Обычный режим")
async def set_normal_mode(message: Message):
    user_id = message.from_user.id
    user_modes[user_id] = MODE_NORMAL
    user_attempts[user_id] = 0
    await message.answer(f"📊 Обычный режим активирован!\n\n{get_photo_tips()}", reply_markup=main_keyboard)

@dp.message(F.text == "🔬 Глубокий анализ")
async def set_deep_mode(message: Message):
    user_id = message.from_user.id
    user_modes[user_id] = MODE_DEEP
    user_attempts[user_id] = 0
    await message.answer(f"🔬 Глубокий анализ активирован!\n\n{get_photo_tips()}", reply_markup=main_keyboard)

# =================================================================
# 🔥 ВЫБОР ПОЛА
# =================================================================
@dp.message(F.text == "🧑 Выбрать пол")
async def select_gender(message: Message):
    user_id = message.from_user.id
    current_gender = user_genders.get(user_id, GENDER_MALE)
    
    keyboard = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="♂️ Мужской"), KeyboardButton(text="♀️ Женский")],
            [KeyboardButton(text="⬅️ Назад в меню")]
        ],
        resize_keyboard=True
    )
    
    current_text = "Мужской" if current_gender == GENDER_MALE else "Женский"
    await message.answer(
        f"🧑 Сейчас выбран пол: **{current_text}**\n\nВыбери новый пол для смены системы рангов:",
        reply_markup=keyboard
    )

@dp.message(F.text == "♂️ Мужской")
async def set_male(message: Message):
    user_id = message.from_user.id
    user_genders[user_id] = GENDER_MALE
    await message.answer("✅ Установлен **мужской** рейтинг (True Adam, Chad, HTN...)", reply_markup=main_keyboard)

@dp.message(F.text == "♀️ Женский")
async def set_female(message: Message):
    user_id = message.from_user.id
    user_genders[user_id] = GENDER_FEMALE
    await message.answer("✅ Установлен **женский** рейтинг (True Eve, Stacy, MTB...)", reply_markup=main_keyboard)

@dp.message(F.text == "⬅️ Назад в меню")
async def back_to_menu(message: Message):
    await message.answer("⬅️ Вернулся в главное меню.", reply_markup=main_keyboard)


@dp.message(F.photo)
async def handle_photo(message: Message):
    try:
        user_id = message.from_user.id
        mode = user_modes.get(user_id, MODE_NORMAL)
        gender = user_genders.get(user_id, GENDER_MALE)
        
        if user_id not in user_attempts:
            user_attempts[user_id] = 0

        await message.answer("⏳ Сканирую лицо, провожу геометрические линии и ставлю точки...")

        photo = message.photo[-1]
        file = await message.bot.get_file(photo.file_id)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            await message.bot.download_file(file.file_path, tmp.name)
            tmp_path = tmp.name
        
        try:
            img_bytes = draw_landmarks_and_return_image(tmp_path)
            if img_bytes:
                await message.answer_photo(
                    photo=BufferedInputFile(img_bytes, filename="scan_result.jpg"),
                    caption="✅ Сканирование завершено! Оси лица и точки."
                )
            else:
                await message.answer("🗺️ Линии и точки не сгенерировались, но я проведу анализ пропорций.")
        except Exception as draw_error:
            logging.error(f"Error sending drawn image: {draw_error}")
            await message.answer("⚠️ Не удалось отправить карту лица, но анализ пропорций продолжается...")

        result = analyze_face_from_image(tmp_path)
        os.unlink(tmp_path)
        
        if result is None or result[0] is None:
            user_attempts[user_id] += 1
            await message.answer(get_error_message(user_attempts[user_id]))
            return
        
        user_attempts[user_id] = 0
        
        psl_score, detailed_scores, metrics = result
        rank = get_psl_rank(psl_score, gender)
        
        face_type_id = find_face_type(gender, metrics)
        
        if mode == MODE_NORMAL:
            response = format_normal_response(psl_score, detailed_scores, rank, gender, face_type_id)
        else:
            response = format_deep_response(psl_score, detailed_scores, rank, gender, face_type_id)
        
        await message.answer(response)
    except Exception as e:
        logging.error(f"Error in handle_photo: {e}")
        await message.answer(f"❌ Произошла ошибка: {e}\n\nПопробуй отправить другое фото (проверь, что у тебя в папке лежит face_landmarker.task).")

@dp.message(F.video_note)
async def handle_video_note(message: Message):
    try:
        user_id = message.from_user.id
        mode = user_modes.get(user_id, MODE_NORMAL)
        gender = user_genders.get(user_id, GENDER_MALE)
        
        if user_id not in user_attempts:
            user_attempts[user_id] = 0

        await message.answer("⏳ Анализирую кружок... Извлекаю первый кадр...")

        video_note = message.video_note
        file = await message.bot.get_file(video_note.file_id)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            await message.bot.download_file(file.file_path, tmp.name)
            video_path = tmp.name
        
        result = analyze_face_from_video(video_path)
        os.unlink(video_path)
        
        if result is None or result[0] is None:
            user_attempts[user_id] += 1
            await message.answer(get_error_message(user_attempts[user_id]))
            return
        
        user_attempts[user_id] = 0
        
        psl_score, detailed_scores, metrics = result
        rank = get_psl_rank(psl_score, gender)
        
        face_type_id = find_face_type(gender, metrics)
        
        if mode == MODE_NORMAL:
            response = format_normal_response(psl_score, detailed_scores, rank, gender, face_type_id)
        else:
            response = format_deep_response(psl_score, detailed_scores, rank, gender, face_type_id)
        
        await message.answer(response)
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")

@dp.message(F.video)
async def handle_video(message: Message):
    try:
        user_id = message.from_user.id
        mode = user_modes.get(user_id, MODE_NORMAL)
        gender = user_genders.get(user_id, GENDER_MALE)
        
        if user_id not in user_attempts:
            user_attempts[user_id] = 0

        await message.answer("⏳ Анализирую видео... Извлекаю первый кадр...")

        video = message.video
        file = await message.bot.get_file(video.file_id)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            await message.bot.download_file(file.file_path, tmp.name)
            video_path = tmp.name
        
        result = analyze_face_from_video(video_path)
        os.unlink(video_path)
        
        if result is None or result[0] is None:
            user_attempts[user_id] += 1
            await message.answer(get_error_message(user_attempts[user_id]))
            return
        
        user_attempts[user_id] = 0
        
        psl_score, detailed_scores, metrics = result
        rank = get_psl_rank(psl_score, gender)
        
        face_type_id = find_face_type(gender, metrics)
        
        if mode == MODE_NORMAL:
            response = format_normal_response(psl_score, detailed_scores, rank, gender, face_type_id)
        else:
            response = format_deep_response(psl_score, detailed_scores, rank, gender, face_type_id)
        
        await message.answer(response)
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")

@dp.message()
async def unknown(message: Message):
    await message.answer(
        "📸 Отправь фото или кружок для оценки!\n\n"
        "Чтобы получить точный PSL с линиями и точками, соблюдай правила:\n"
        "☀️ Хороший свет\n"
        "👀 Смотри в камеру (анфас)\n"
        "🚫 Без очков и волос на лице\n\n"
        "Выбери режим через кнопки 👇",
        reply_markup=main_keyboard
    )

async def main():
    bot = Bot(token=TOKEN)
    
    if options is None:
        logging.warning("🤖 Бот запущен, но файл модели не найден. Сканирование не будет работать.")
    else:
        logging.info("🤖 Бот запущен с правдивой базой типажей и строгими пропорциями!")

    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())