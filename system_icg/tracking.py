import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def compute_histogram(img):
    
    """
    Calcula un histograma 2D en el espacio de color HSV (canales H y S)
    de una ROI.
    
    El histograma se normaliza con norma L1 y los canales utilizados son H
    (0-179) y S (0-255) con 30-32 bins.
    
    Args:
        img (Matlike): Región de interés a procesar y trackear.
    
    Returns:
        hist2d (Matlike): Histograma 2D normalizado.
    """
    
    if img is None or img.size == 0:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # Convierte la ROI a espacio de color HSV (Hue, Saturation, Value)
    mask = cv2.inRange(hsv, (0, 0, 40), (180, 255, 255))

    hist2d = cv2.calcHist(images=[hsv], channels=[0, 1], # H y S
        mask=mask,histSize=[30, 32], # Bines
        ranges=[0, 180, 0, 256] # H: 0–179, S: 0–255
    )

    cv2.normalize(hist2d, hist2d, 1.0, 0, cv2.NORM_L1) # Normalización del histograma
    return hist2d

def compute_lbp(img):
    
    """
    Calcula Local Binary Pattern (LBP) de una ROI utilizando el método "uniform"
    formalizando un histograma de texturas
    
    Args:
        img (Matlike): Región de interés a procesar y trackear.
    
    Returns:
        hist (Matlike): Histograma LBP normalizado P + 2 bins.
    """
    
    P = 16 # Número de puntos vecinos
    R = 2 # Radio de patrón
    
    if img is None or img.size == 0:
        return None

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Convierte la imagen a escala de grises

    lbp = local_binary_pattern(img, P, R, method="uniform") # Se aplica LBP
    n_bins = P + 2
    histLBP, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins)) # Se crea el histograma resultante de P + 2 bins para representar LBP

    histLBP = histLBP.astype("float")
    histLBP /= (histLBP.sum() + 1e-6)

    return histLBP

def compute_sift(img):
    
    """
    Calcula keypoints y descriptores SIFT (de forma) de una ROI.
    
    Args:
        img (Matlike): Región de interés a procesar y trackear.
    
    Returns:
        tuple: (keypoints, descriptors)
            - keypoints: Lista de keypoints detectados (KeyPoint)
            - descriptors: Array de descriptores SIFT (Matlike)
    """
    
    if img is None or img.size == 0:
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Convierte la imagen a escala de grises

    sift = cv2.SIFT_create(nfeatures=100) # Se crea SIFT
    keypoints, descriptors = sift.detectAndCompute(gray, None) # Se aplica SIFT

    if descriptors is None or len(keypoints) < 3: # Validación de resultados
        return None, None

    return keypoints, descriptors

def compare_lbp(hist1, hist2):
    
    """
    Compara dos histogramas LBP utilizando la distancia euclidiana
    proporcionando una métrica descriptiva para la textura a evaluar
    
    Args:
        hist1 (Matlike): Primer histograma LBP.
        hist2 (Matlike): Segundo histograma LBP.
    
    Returns:
        float: Distancia euclidiana entre histogramas 
            (Menor distancia = mayor similitud [0 = idénticos]
             Mayor distancia = menos similitud [1 = únicos])
    """
    
    if hist1 is None or hist2 is None:
        return 1.0
    return np.linalg.norm(hist1 - hist2) # Distancia euclidiana

def compare_sift(desc1, desc2):
    
    """
    Compara descriptores SIFT utilizando matching con ratio test de Lowe
    proporcionando una métrica descriptiva para la forma a evaluar
    
    Args:
        desc1 (Matlike): Descriptores SIFT de la primera imagen.
        desc2 (Matlike): Descriptores SIFT de la segunda imagen.
    
    Returns:
        float: Distancia de similitud entre matches buenos           
            (Menor distancia = mayor similitud [0 = idénticos]
             Mayor distancia = menos similitud [1 = únicos])
    """
    
    if desc1 is None or desc2 is None:
        return 1.0

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False) # BFMatcher con NORM_L2

    matches = bf.knnMatch(desc1, desc2, k=2) # Lista de matches entre descriptores

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance: # Filtración de matches por Ratio test de Lowe (0.60)
            good.append(m) # Lista de matches "buenos" entre descriptores

    ratio = len(good) / len(matches) # Ratio entre matches totales y matches "buenos"
    return 1.0 - ratio # Se "Convierte" ratio de matches "buenos" a distancia

def recover_roi(frame, bbox, counter, hist, lbp, desc):
    
    """
    Intenta recuperar la ROI perdida durante el trackeo combinando descriptores de color, textura y forma
    (HS, LBP y SIFT, respectivamente) con referencia dual (reciente y anterior).
    
    Realiza una búsqueda exhaustiva en un área expandida alrededor de la posición
    de referencia de la ROI, evaluando ventanas candidatas mediante métricas descriptivas 
    con dos referencias (reciente y anterior).
    
        - Criterios de aceptación:
            * Mejor score < 0.45
    
    Args:
        frame (Matlike): Imagen completa donde buscar la ROI.
        bbox_ref (Tuple): Proporciones de ROI de referencia [x, y, w, h].
        counter (int): Contador de recuperaciones fallidas (recovery inválidas).
        hist (tuple): Histogramas HS de referencia (reciente y anterior)
        lbp (tuple): Histogramas LBP de referencia (reciente y anterior)
        desc (tuple): Descriptores SIFT de referencia (reciente y anterior)
    
    Returns:
        tuple: (success, bbox)
            - success (bool): True si se recuperó exitosamente, False en caso contrario.
            - bbox (Tuple): ROI recuperada [x, y, w, h] si success es True.
    """
    
    step = 25 # Paso de búsqueda en píxeles
    search_margin = 130 + counter*counter # Margen de búsqueda de recuperación alrededor del ROI de referencia
    
    x, y, w, h = map(int, bbox)
    h_frame, w_frame = frame.shape[:2]

    # Definir área de búsqueda (dentro de los límites)
    x0 = int(max(0, x - search_margin))
    y0 = int(max(0, y - search_margin))
    x1 = int(min(w_frame, x + w + search_margin))
    y1 = int(min(h_frame, y + h + search_margin))
    
    best_score = float('inf') # Puntuación de comparación para afirmar la recuperación
    best_bbox = None # Proporciones resultantes tras la búsqueda de recuperación

    for yy in range(int(y0), int(y1 - h + 1), int(step)):
        for xx in range(int(x0), int(x1 - w + 1), int(step)):
            
            window = frame[yy:yy+h, xx:xx+w] # Ventana deslizante de búsqueda
            if window.shape[0] != h or window.shape[1] != w:
                continue

            hist_curr = compute_histogram(window) # Histograma HS de la ventana deslizante iterada
            if hist_curr is None:
                continue
            # Comparación HS entre referencia válida (reciente) y ventana deslizante
            hist_score = cv2.compareHist(hist[0], hist_curr, cv2.HISTCMP_CHISQR) if hist[0] is not None else 1.0
            # Comparación HS entre referencia válida (anterior) y ventana deslizante
            hist_prev_score = cv2.compareHist(hist[1], hist_curr, cv2.HISTCMP_CHISQR) if hist[1] is not None else 1.0
            hist_score = min(hist_score / 3.0, 1.0)
            hist_prev_score = min(hist_prev_score / 3.0, 1.0)
            
            lbp_curr = compute_lbp(window) # Histograma LBP de la ventana deslizante iterada
            if lbp_curr is None:
                continue
            # Comparación LBP entre referencia válida (reciente) y ventana deslizante
            lbp_score = compare_lbp(lbp[0], lbp_curr) if lbp[0] is not None else 1.0
            # Comparación LBP entre referencia válida (anterior) y ventana deslizante
            lbp_prev_score = compare_lbp(lbp[1], lbp_curr) if lbp[1] is not None else 1.0
            
            _, desc_curr = compute_sift(window) # Descriptor SIFT de la ventana deslizante iterada
            # Comparación SIFT entre referencia válida (reciente) y ventana deslizante
            sift_score = compare_sift(desc[0], desc_curr) if desc[0] is not None else 1.0
            # Comparación SIFT entre referencia válida (anterior) y ventana deslizante
            sift_prev_score = compare_sift(desc[1], desc_curr) if desc[1] is not None else 1.0
            
            # Puntuación global (sumatorio ponderado de los tres descriptores)
            global_score = 0.4 * hist_score + 0.3 * lbp_score + 0.3 * sift_score
            global_prev_score = 0.4 * hist_prev_score + 0.3 * lbp_prev_score + 0.3 * sift_prev_score
            candidate_score = min(global_score, global_prev_score) # Candidato con mejor puntuación de ambas referencias
                      
            # Evalúa el candidato con la mejor puntuación obtenida (la más mínima) hasta ahora, y si mejora, se utiliza su puntuación 
            if candidate_score < best_score: 
                best_score = candidate_score
                best_bbox = (xx, yy, w, h)
    
    # Aplicando criterios de aceptación para confirmar si es posible una recuperación
    if best_bbox is not None and best_score < 0.45: 
        print("ENCONTRADO")
        print(best_bbox)
        print(best_score)
        return True, best_bbox
    else:
        return False, None
    
def tracking_task(tracker, frame, roi, bbox, hist, lbp, desc, lost, valid, validation):

    """
    Refresca las proporciones del ROI para el seguimiento (tracking) de píxeles.

    Actualiza las coordenadas y dimensiones de una región de interés
    (ROI) utilizando un tracker CSRT (Discriminative Correlation Filter with
    Channel and Spatial Reliability). El tracker sigue el objeto de interés
    por cada fotograma, permitiendo mantener el ROI actualizado frame a frame.
    
    Hay dos modelos de tracking: modo simple o modo validación. El modo simple
    trackea con CRST sin ninguna validación externa, considerando solo el factor
    de éxito dado por el propio algoritmo, lo cual en caso de perdida directa de
    la zona de seguimiento lo hace ineficiente. En cambio, el modo validación,
    aplica evaluaciones mediante descriptores de color, de textura, y de forma;
    durante el seguimiento. Existen tres estados: Válido, Dudoso, No válido.
    
    Estados de validación:
        - VÁLIDO (score < 0.45): ROI confiable, resetea el contador de perdida e
        incrementa el contador de validación 
        - DUDOSO (0.45 <= score < 0.725): ROI aceptable, incrementa el contador de perdida y
        detiene el contador de validación
        - NO VÁLIDO (score >= 0.725): ROI rechazada, incrementa duramente el contador de perdida
        y resetea el contador de validación
        
    En caso que el contador de perdida alcance un umbral de perdida total, se inicia
    el modo recuperación automática.
    
    Nota:
        - Se utiliza referencia dual (reciente y anterior)

    Args:
        tracker (TrackerCSRT): Tracker con algoritmo CSRT asociado al ROI.
            Este tracker es responsable de seguir la región de interés en
            la secuencia de video.
        frame (MatLike): Imagen original que el tracker utiliza como referencia
            para seguir el ROI dibujado. Corresponde al frame actual del video.
        roi (tuple): Iinformación de la ROI (id, [x, y, w, h] originales).
        bbox (tuple): Proporciones de referencia [x, y, w, h] (última validación refrescada).
        hist (tuple): Histogramas HS de referencia (reciente y anterior)
        lbp (tuple): Histogramas LBP de referencia (reciente y anterior)
        desc (tuple): Descriptores SIFT de referencia (reciente y anterior)
        lost[0] (int): Contador de frames consecutivos donde la ROI se considera perdida (tracking).
        lost[1] (int): Contador de recuperaciones fallidas (recovery inválidas).
        valid (int): Contador de frames consecutivos donde la ROI es válida.
        validation (bool): Modo de tracking.
            - True: Validación completa con histograma, LBP y SIFT.
            - False: Modo simple sin validación (tracker CRST directo)

    Returns:
        tuple:
            - roi_id (int): Identificador del ROI
            - success (bool): Verificador del tracking exitoso:
                * True si el tracker pudo localizar el ROI en el frame actual
                * False en caso contrario
            - bbox (list): Nuevas proporciones del ROI trackeado en formato
            [x, y, w, h], donde (x, y) es la nueva esquina superior izquierda
            y (w, h) son el nuevo ancho y nuevo alto respectivamente.
            - lost[0] (int): Contador actualizado de frames perdidos.
            - valid (int): Contador actualizado de frames válidos.
            - recovery_flag (bool or None): Bandera de recuperación (recovery)
                * True si se realizó recuperación exitosa
                * False si falló 
                * None si no hubo recuperación
    """

    max_recovery_frames = 18
    
    if validation:
        max_size = 160
        min_size = 140
    else:
        max_size = 999
        min_size = 5
    
    if tracker is None:
        return roi[0], False, None, lost[0], valid, None
       
    success, new_bbox = tracker.update(frame)  # Actualizar tracker
    height, width = frame.shape[:2] # Tamaño de ventana
    x_init, y_init, w_init, h_init = roi[1] # Proporciones inciales al crearse ROI
    if success:
        x, y, w, h = [int(v) for v in new_bbox]

        if w <= 0 or h <= 0: # Tamaño inválido
            print(f"ROI {roi[0]}: VACIO")
            return roi[0], False, roi[1], lost[0], valid, None 

        if x >= width or y >= height or x + w <= 0 or y + h <= 0: # Coordenadas inválidas 
            print(f"ROI {roi[0]}: FUERA")
            return roi[0], True, bbox[0], lost[0], valid, None 

        # Restringir proporciones de ROI
        w = min(max(min(w, w_init), min_size), max_size)
        h = min(max(min(h, h_init), min_size), max_size)
        if lost[1] <= 10:
            x = max(0, min(x, width - w))
            y = max(0, min(y, height - h))
        else:
            x = max(0, (width - w) // 2)
            y = max(0, (height - h) // 2)
        
        if x == 0 or y == 0: # Ajustar coordenadas origen inválidas 
            x = x_init
            y = y_init
            
        if not validation: # --- MODO SIMPLE (sin validación) ---
            print(f"ROI {roi[0]}: VÁLIDO (SIMPLE)")
            return roi[0], True, [x, y, w, h], lost[0], valid, None
        else: # --- MODO VALIDACIÓN (descriptores y contadores) ---
            roi_current = frame[y:y+h, x:x+w] # Extraer ROI actual
            
            hist_curr = compute_histogram(roi_current) # HS actual
            lbp_curr = compute_lbp(roi_current) # LBP actual
            _, desc_curr = compute_sift(roi_current) # SIFT actual

            # Comprobación de métricas HS (con reciente y anterior)
            hist_score = cv2.compareHist(hist[0], hist_curr, cv2.HISTCMP_CHISQR) if hist[0] is not None else 1.0
            hist_prev_score = cv2.compareHist(hist[1], hist_curr, cv2.HISTCMP_CHISQR) if hist[1] is not None else 1.0
            hist_score = min(hist_score / 3.0, 1.0)
            hist_prev_score = min(hist_prev_score / 3.0, 1.0)
            
            # Comprobación de métricas LBP (con reciente y anterior)
            lbp_score = compare_lbp(lbp[0], lbp_curr) if lbp[0] is not None else 1.0
            lbp_prev_score = compare_lbp(lbp[1], lbp_curr) if lbp[1] is not None else 1.0
            
            # Comprobación de métricas SIFT (con reciente y anterior)
            sift_score = compare_sift(desc[0], desc_curr) if desc[0] is not None else 1.0
            sift_prev_score = compare_sift(desc[1], desc_curr) if desc[1] is not None else 1.0
            
            # Puntuación global (sumatorio ponderado de los tres descriptores)
            global_score = 0.4 * hist_score + 0.3 * lbp_score + 0.3 * sift_score
            global_prev_score = 0.4 * hist_prev_score + 0.3 * lbp_prev_score + 0.3 * sift_prev_score
            min_score = min(global_score, global_prev_score)
            
            if min_score < 0.45: # Verificar si es válido
                print(f"ROI {roi[0]}: VÁLIDO (FACTORES)")
                print(f"V[ROI {roi[0]}] HIST: {hist_score:.3f} LBP: {lbp_score:.3f} SIFT: {sift_score:.3f} → SCORE: {global_score:.3f} | SCORE_PREV: {global_prev_score:.3f}")
                lost[0] = 0 
                valid += 1
                return roi[0], True, [x, y, w, h], lost[0], valid, None 
            elif min_score < 0.725: # Verificar si es dudoso
                print(f"ROI {roi[0]}: DUDOSO (FACTORES)") 
                print(f"P[ROI {roi[0]}] HIST: {hist_score:.3f} LBP: {lbp_score:.3f} SIFT: {sift_score:.3f} → SCORE: {global_score:.3f} | SCORE_PREV: {global_prev_score:.3f}")
                lost[0] += 1
                if lost[0] < max_recovery_frames:
                    return roi[0], True, [x, y, w, h], lost[0], valid, None 
            else: # Verificar si es inválido
                lost[0] += 2
                valid = 0
                print(f"ROI {roi[0]}: NO VALIDO (FACTORES)")
                print(f"N[ROI {roi[0]}] HIST: {hist_score:.3f} LBP: {lbp_score:.3f} SIFT: {sift_score:.3f} → SCORE: {global_score:.3f} | SCORE_PREV: {global_prev_score:.3f}")
    else: 
        if (not validation): # --- MODO SIMPLE (sin validación) ---
            print(f"ROI {roi[0]}: CRST PERDIDO (SIMPLE)")
            return roi[0], False, None, lost[0], valid, None
        
        # --- MODO VALIDACIÓN (descriptores y contadores) ---
        lost[0] += 3
        valid = 0
        print(f"ROI {roi[0]}: CRST PERDIDO (FACTORES)")
    
    if lost[0] < max_recovery_frames: # Intentar recuperación si el contador alcanza el umbral
        return roi[0], False, None, lost[0], valid, None
    else: 
        print(f"ROI {roi[0]}: EN RECUPERACIÓN...")
        recovered, recovered_bbox = recover_roi(frame, bbox[1], lost[1], hist, lbp, desc)
        if recovered and recovered_bbox is not None: # ¿Recuperación exitosa?
            x, y, w, h = recovered_bbox
            
            # Corregir límites de ventana y proporciones de ROI
            w = min(max(min(w, w_init), min_size), max_size)
            h = min(max(min(h, h_init), min_size), max_size)
            x = max(0, min(x, width - w))
            y = max(0, min(y, height - h))
            
            lost[0] = 0
            valid = 0
            print(f"ROI {roi[0]}: RECUPERADO")
            return roi[0], True, [x, y, w, h], lost[0], valid, True
        else:
            print(f"ROI {roi[0]}: NO RECUPERADO")
            return roi[0], False, None, lost[0], valid, False