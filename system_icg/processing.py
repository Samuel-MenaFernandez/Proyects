import cv2
import numpy as np
from pathlib import Path
import os
import subprocess
import platform

def initModeExecution():
    
    """
    Inicializa el modo de ejecución del programa y selecciona la fuente de captura
    (en caso de que se active dicho modo). Existen dos modos:

    - Modo LOCAL -> 0: procesamiento de archivos locales (video o imagen). Para
      ello, se indica la ruta de los archivos a procesar mediante un directorio
    - Modo CAPTURA -> 1: procesamiento de una fuente de captura en vivo, (OBS o
      stream RTMP/UDP). Estos dos capturadores se basan en: 
            * OBS: Dispositivo DSHOW correspondiente (cámara virtual).
            * RTMP/UDP: URL del servidor configurado
            
    Nota:
        En caso de fallo de captura, se retrocede a modo local automáticamente.

    Returns:
        tuple:
            - files (list[Path]): Lista de archivos locales detectados en el directorio
              "code/photos" con extensiones .jpg, .mp4 o .m4v.
            - mod (bool): Bandera que indica si se está en modo captura (True)
              o modo local (False).
            - cap (VideoCapture): Objeto capturador inicializado según lo indicado por
              el usuario, o None si se optó por modo local sin captura.
    """

    mod = None
    type = None
    cap = None
    files = []
    
    ffmpeg_path = Path(__file__).parent.parent / "ffmpeg" / "bin" / "ffmpeg.exe"
    os.environ["PATH"] = str(ffmpeg_path.parent) + os.pathsep + os.environ["PATH"]
    cmd = [
        str(ffmpeg_path),
        "-listen", "1",
        "-i", "rtmp://127.0.0.1:1935/live/test",
        "-c", "copy",
        "-f", "mpegts",
        "udp://127.0.0.1:1234"
    ]
    ffmpeg_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print("Servidor lanzado...")

    # Ajusta la ruta del directorio con los archivos a procesar
    rut = Path(__file__).parent.parent / "images_videos"
    extensions = ("*.jpg", "*.mp4", "*.png", "*.m4v")
    for ext in extensions:
        files.extend(rut.glob(ext)) # Almacenamos las rutas de los archivos a procesar
    
    while True: # Lectura de teclado
        try:
            mod_cap = int(input("Introduce tu modo de captura [LOCAL] -> 0 o [CÁMARA] -> 1: "))
            if mod_cap == 0:
                print("Modo local activado (video e imagen)")
                mod = False
                break
            elif mod_cap == 1:
                print("Modo captura activado (captura de video)")
                mod = True
                if platform.system() == "Windows":
                    from pygrabber.dshow_graph import FilterGraph
                    while True:
                        try:
                            type_cap = int(input("Introduce tu tipo [OBS] -> 0 o [RTMP] -> 1: "))
                            if type_cap == 0:
                                print("Captura en OBS activada")
                                type = False
                                break
                            elif type_cap == 1:
                                print("Captura mediante RTMP activada")
                                type = True
                                break
                            else:
                                print("Tipo de captura incorrecto. Intenta de nuevo.")
                                continue
                        except ValueError:
                            print("Entrada no válida. Debes introducir 0 o 1.")
                            continue
                    break
                else:
                    print("Captura mediante RTMP activada")
                    type = True 
            else:
                print("Modo de ejecución incorrecto. Intenta de nuevo.")
                continue
        except ValueError:
            print("Entrada no válida. Debes introducir 0 o 1.")
            continue
    
    if type is not None: # Si el modo local no se ha activado
        if type: # RMTP/UDP
            open = False
            for _ in range(3): # Intentos de conexión con el servidor RMTP
                print("Intentando conexión...")
                cap = cv2.VideoCapture("udp://127.0.0.1:1234?fifo_size=5000000&overrun_nonfatal=1&buffer_size=65536", cv2.CAP_FFMPEG)
                if cap.isOpened():
                    print("Conexión exitosa RMTP/UDP")
                    open = True
                    break
            if not open:
                print("Error: no se puede capturar, iniciando modo local...")
                mod = False
                cap = None
        else: # OBS
            graph = FilterGraph()
            devices = graph.get_input_devices() # Dispostivos (de captura) disponibles dentro del equipo
            for i, name in enumerate(devices):
                if "OBS" in name: # Dispostivo OBS
                    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                    print("Usando:", name)
                    if cap is None or not cap.isOpened():
                        print("Error: no se puede capturar, iniciando modo local...")
                        mod = False
                        cap = None
    return files, mod, cap

def draw_ui_image(display, cap):
    
    """
    Dibuja la interfaz gráfica correspondiente al modo de reproducción de imagen fija.

    Añade información contextual en la esquina inferior derecha del frame actual,
    incluyendo controles de navegación, el modo activo y el estado de disponibilidad
    de captura.
    
    Elementos representados:
        - Controles de navegación: "A (izq) / D (der)"
        - Texto del modo: "IMAGEN"
        - Estado de captura: "DISPONIBLE (S)" si `cap` está inicializado

    Args:
        display (MatLike): Imagen sobre la que se dibuja la interfaz gráfica.
        cap (VideoCapture: Objeto de captura de vídeo en TR. Si es distinto de
            None, se considera que la captura está disponible.

    Returns:
        display (MatLike): Imagen modificada con la interfaz gráfica dibujada.
    """
    
    base_y = display.shape[0] - 20
    x_margin = 20

    nav_text = "A (izq) \ D (der)"
    (w, h), _ = cv2.getTextSize(nav_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    x = display.shape[1] - w - x_margin
    cv2.putText(display, nav_text, (x, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    
    text = "IMAGEN FIJA"
    (w2, h2), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x2 = display.shape[1] - w2 - x_margin
    cv2.putText(display, text, (x2, base_y - h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    if cap is not None:
        cap_text = "MODO CAM (S)" 
        (w3, _), _ = cv2.getTextSize(cap_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x3 = display.shape[1] - w3 - x_margin
        cv2.putText(display, cap_text, (x3, base_y - h - h2 - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        
    exit_text = "EXIT (ESC)"
    (w4, h4), _ = cv2.getTextSize(exit_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x4 = x_margin
    cv2.putText(display, exit_text, (x4, 20 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128,0,255), 2)
    
    return display

def draw_ui_video(display, cap, mode_tracking, tracking, processing, pause):
    
    """
    Dibuja la interfaz gráfica correspondiente al modo de reproducción de vídeo.

    Muestra información contextual en la esquina inferior derecha del frame actual,
    incluyendo controles de navegación, el modo activo y el estado de disponibilidad
    de captura.
    
    Elementos representados:
        - Controles de navegación: "A (izq) / D (der)"
        - Texto del modo: "VIDEO"
        - Estado de captura: "DISPONIBLE (S)" si `cap` está inicializado
        - Procesamiento (ACTIVO o NO)
        - Funcionalidad Tracking (ACTIVA o NO)
        - Modo de tracking "VALIDATION" o "SIMPLE"

    Args:
        display (MatLike): Imagen sobre la que se dibuja la interfaz gráfica.
        cap (VideoCapture: Objeto de captura de vídeo en TR. Si es distinto de
            None, se considera que la captura está disponible.
        mode_tracking (bool): Bandera de modo de trackeo (simple o validación)
            para dibujar el modo actual indicado por el usuario. 
        tracking: Bandera de funcionalidad de tracking
        pause: Bandera de pausado de video

    Returns:
        display (MatLike): Imagen modificada con la interfaz gráfica dibujada.
    """
    
    base_y = display.shape[0] - 20
    x_margin = 20

    nav_text = "A (izq) \ D (der)"
    (w, h), _ = cv2.getTextSize(nav_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    x = display.shape[1] - w - x_margin
    cv2.putText(display, nav_text, (x, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    text = "VIDEO"
    (w2, h2), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x2 = display.shape[1] - w2 - x_margin
    cv2.putText(display, text, (x2, base_y - h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    if cap is not None:
        cap_text = "MODO CAM (S)" 
        (w3, _), _ = cv2.getTextSize(cap_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x3 = display.shape[1] - w3 - x_margin
        cv2.putText(display, cap_text, (x3, base_y - h - h2 - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        
    if mode_tracking:
        tracking_text = "VALIDATION (V)"
    else:
        tracking_text = "SIMPLE (V)"
    
    (w4, h4), _ = cv2.getTextSize(tracking_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x4 = x_margin
    cv2.putText(display, tracking_text, (x4, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    tracking_text = "TRACKING (F)"
    if tracking:
        tracking_state = (255,0,255)
    else:
        tracking_state = (255,255,255)
    
    (w5, h5), _ = cv2.getTextSize(tracking_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x5 = x_margin
    cv2.putText(display, tracking_text, (x5, base_y - h4 - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, tracking_state, 2)
    
    grafics_text = "GRAPHICS (G)"
    (w5b, h5b), _ = cv2.getTextSize(grafics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x5b = x_margin
    cv2.putText(display, grafics_text, (x5b, base_y - h5 - 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    exit_text = "EXIT (ESC)"
    (w6, h6), _ = cv2.getTextSize(exit_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x6 = x_margin
    cv2.putText(display, exit_text, (x6, 20 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128,0,255), 2)
    
    if processing:
        processing_state = (255,255,255)
    else:
        processing_state = (0,255,0)
    
    process_text = "NO PROCESSING (C)"
    (w7, h7), _ = cv2.getTextSize(process_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x7 = x_margin
    cv2.putText(display, process_text, (x7, 20 + h6 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, processing_state, 2)
    
    if pause:
        pause_text = "PLAY (SPACE)"
    else:
        pause_text = "PAUSE (SPACE)"
        
    (w8, h8), _ = cv2.getTextSize(pause_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x8 = x_margin
    cv2.putText(display, pause_text, (x8, 20 + h7 + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    return display

def draw_ui_capture(display, mode_tracking, tracking, processing, pause):
    
    """
    Dibuja la interfaz gráfica correspondiente al modo de reproducción de imagen fija.

    Muestra información contextual en la esquina inferior derecha del frame actual,
    incluyendo controles de navegación, el modo activo y el estado de disponibilidad
    de captura.
    
    Elementos representados:
        - Control de retorno: "REGRESAR (S)"
        - Texto del modo: "CAPTURA TR"
        - Captura de procesamiento (ACTIVA o NO)
        - Funcionalidad Tracking (ACTIVA o NO)
        - Procesamiento (ACTIVO o NO)
        - Modo de tracking "VALIDATION" o "SIMPLE"
        - Play/Pause de vídeos

    Args:
        display (MatLike): Imagen sobre la que se dibuja la interfaz gráfica.
        mode_tracking (bool): Bandera de modo de trackeo (simple o validación)
            para dibujar el modo actual indicado por el usuario.
        tracking: Bandera de funcionalidad de tracking
        pause: Bandera de pausado de video

    Returns:
        display (MatLike): Imagen modificada con la interfaz gráfica dibujada.
    """
    
    base_y = display.shape[0] - 20
    x_margin = 20

    nav_text = "MODO LOCAL (S)"
    (w, h), _ = cv2.getTextSize(nav_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
    x = display.shape[1] - w - x_margin
    cv2.putText(display, nav_text, (x, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    
    text = "CAPTURA TR"
    (w2, h2), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x2 = display.shape[1] - w2 - x_margin
    cv2.putText(display, text, (x2, base_y - h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    if mode_tracking:
        tracking_text = "VALIDATION (V)"
    else:
        tracking_text = "SIMPLE (V)"
    
    (w3, h3), _ = cv2.getTextSize(tracking_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x3 = x_margin
    cv2.putText(display, tracking_text, (x3, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    tracking_text = "TRACKING (F)"
    if tracking:
        tracking_state = (255,0,255)
    else:
        tracking_state = (255,255,255)
    
    (w4, h4), _ = cv2.getTextSize(tracking_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x4 = x_margin
    cv2.putText(display, tracking_text, (x4, base_y - h3 - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, tracking_state, 2)
    
    grafics_text = "GRAFICS (G)"
    (w4b, h4b), _ = cv2.getTextSize(grafics_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x4b = x_margin
    cv2.putText(display, grafics_text, (x4b, base_y - h4 - 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    
    exit_text = "EXIT (ESC)"
    (w5, h5), _ = cv2.getTextSize(exit_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x5 = x_margin
    cv2.putText(display, exit_text, (x5, 20 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128,0,255), 2)
        
    if processing:
        processing_state = (255,255,255)
    else:
        processing_state = (0,255,0)
        
    process_text = "NO PROCESSING (C)"
    (w6, h6), _ = cv2.getTextSize(process_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x6 = x_margin
    cv2.putText(display, process_text, (x6, 20 + h5 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, processing_state, 2)
    
    if pause:
        pause_text = "PLAY (SPACE)"
    else:
        pause_text = "PAUSE (SPACE)"
        
    (w7, h7), _ = cv2.getTextSize(pause_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x7 = x_margin
    cv2.putText(display, pause_text, (x6, 20 + h6 + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        
    return display

def refresh(shape: list, frame, display):
            
    """
    Refresca (limpia) el display principal preservando una región de interés específica.

    Realiza una limpieza parcial de la pantalla principal (ideal para análisis en imágenes
    fijas), eliminando el contenido fuera del área especificada mientras se mantiene intacta
    la región de interés (ROI) y sus elementos visuales asociados (como los valores de
    procesamiento calculados como la intensidad o las funcionalidades presentes en sus márgenes).

    Args:
        shape (list): Proporciones de la región de interés a preservar.
            La lista debe contener [x, y, w, h] donde:
            - x, y: Coordenadas de la esquina superior izquierda en píxeles
            - w, h: Ancho y alto del ROI en píxeles
        frame (MatLike): Imagen original
        display (MatLike): Display de visualización (dibujado de ROI)

    Returns:
        display (MatLike): Display de visualización modificado y refrescado (dibujado de ROI)
    """
    
    x, y, w, h = shape
    H, W = frame.shape[:2] # Coge la proporciones de la imagen original

    margin_y = 33   # margen superior e inferior
    if(h > 5 and w > 5 and w < 30): # Considera que sea una zona de interés y que sea poco ancha para así incorporar más o menos margen de refresco
        margin_x = 40 # margen lateral
    else:
        margin_x = 7 # margen lateral

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(W, x + w + margin_x)
    y2 = min(H, y + h + margin_y)

    display[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
    return display

def equalizerCLAHE(image, process_mode, stream, clahe):
        
    """
    Aplica el ecualizador CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Este ecualizador de histograma se diferencia del modelo clásico al ofrecer
    resultados superiores donde se requiere preservar detalles finos y evitar
    la amplificación excesiva de ruido. Las características del algoritmo son:
    - Dividir la imagen en pequeñas regiones (tiles)
    - Aplicar ecualización de histograma a cada tile de forma independiente
    - Realizar interpolación entre regiones para evitar bordes artificiales
    - Limitar el contraste para prevenir amplificación de ruido

    Nota:
        Este filtro es computacionalmente pesado.

    Args:
        image (MatLike): Imagen original con resolución completa a la que se
            aplicará la ecualización. Debe tener el tamaño original para
            crear correctamente la división de tiles.
        process_mode (bool): Bandera que indica el modo de ejecución:
            - True: Procesamiento por GPU
            - False: Procesamiento por CPU
        stream (cuda_Stream): Cola de procesamiento para GPU
        clahe (CLAHE): Objeto ecualizador CLAHE

    Returns:
        MatLike: Región de interés resultante después de aplicar la ecualización
        CLAHE del histograma.
    """
    
    if process_mode:  # Modo GPU
        # Cargar imagen en GPU
        gpu_img = cv2.cuda_GpuMat()
        gpu_img.upload(image, stream=stream)
        
        lab_gpu = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2LAB) # Formaliza (en GPU) la imagen sobre el espacio LAB (Luminosidad, Rojo, Azul)
        
        # Separa (en GPU) los canales (l,a,b)
        l_gpu = cv2.cuda_GpuMat(lab_gpu.size(), cv2.CV_8UC1)
        a_gpu = cv2.cuda_GpuMat(lab_gpu.size(), cv2.CV_8UC1)
        b_gpu = cv2.cuda_GpuMat(lab_gpu.size(), cv2.CV_8UC1)
        cv2.cuda.split(lab_gpu, [l_gpu, a_gpu, b_gpu], stream=stream)
        
        # Aplicamos el ecualizador CLAHE (en GPU) sobre el canal L
        l2_gpu = clahe.apply(l_gpu, stream=stream)
        
        # Unimos (en GPU) los canales (l ajustado, a,b)
        lab_new_gpu = cv2.cuda_GpuMat(lab_gpu.size(), lab_gpu.type())
        cv2.cuda.merge([l2_gpu, a_gpu, b_gpu], lab_new_gpu, stream=stream)

        result_gpu = cv2.cuda.cvtColor(lab_new_gpu, cv2.COLOR_LAB2BGR, stream=stream) # Volvemos al espacio BGR (en GPU)
        
        return result_gpu.download(stream=stream) # Descargar resultado del algoritmo CLAHE en CPU
    
    else: # Modo CPU
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) # Formaliza la imagen sobre el espacio LAB (Luminosidad, Rojo, Azul)
        l,a,b = cv2.split(lab) # Separa los canales (l,a,b)

        # Aplicamos el ecualizador CLAHE sobre el canal L
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)) # clipLimit para determinar cuánto contraste aplicar
                                                                # tileGridSize para definir las regiones de la ecualización local
        l2 = clahe.apply(l)

        lab = cv2.merge((l2,a,b)) # Unimos los canales (l ajustado, a,b)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) # Volvemos al espacio BGR
    
def calc_int(final_mask, v_channel, s_channel, h, w):
    
    """
    Calcula métricas de intensidad y genera un mapa de calor a partir de la segmentación ICG.

    Determina la intensidad máxima y la intensidad media ponderada
    del ICG (Verde de Indocianina) segmentado. Utiliza los canales de luminosidad
    (V) y saturación (S) del espacio de color HSV para calcular estas métricas.
    Adicionalmente, genera un mapa de calor que representa la distribución de
    intensidad en la región segmentada (azul para poca intensidad, rojo para alta intensidad).

    El proceso se basa en:
    - Canal V (Value/Luminosidad): Para determinar la intensidad del verde
    - Canal S (Saturación): Para evaluar la pureza del color
    - Máscara de segmentación: Para delimitar las áreas con ICG activo

    Args:
        final_mask (MatLike): Máscara final de la segmentación del ICG.
            Define las áreas donde se ha detectado presencia de ICG.
        v_channel (MatLike): Canal de luminosidad (Value) del espacio HSV.
            Representa la intensidad del color verde.
        s_channel (MatLike): Canal de saturación (Saturation) del espacio HSV.
            Representa la pureza del color verde.
        h (int): Alto de la región de interés procesada en píxeles.
        w (int): Ancho de la región de interés procesada en píxeles.

    Returns:
        tuple: Contiene los siguientes elementos:
            - mean_int (float): Intensidad media ponderada del ICG, que representa
            la relación verde sobre tejido.
            - max_int (float): Intensidad máxima del ICG, correspondiente al
            verde más intenso detectado en la región.
            - updated_heatmap (NDArray): Mapa de calor con valores normalizados
            en el rango [0, 1] que representa la distribución espacial de
            la intensidad máxima.
    """
    
    mask_bool = final_mask > 0
    if np.any(mask_bool):
        valid_v = v_channel.astype(np.float32) * (1/255.0) # Normalización del canal V al rango [0,1]
        valid_s = s_channel.astype(np.float32) * (1/255.0) # Normalización del canal S al rango [0,1]
        
        # Fórmula de intensidad ponderada
        intensity_full = valid_v * valid_s
        valid_intensities = intensity_full[mask_bool]
        mean_int = np.mean(valid_intensities) * 100 # Cálculo de la intensidad media
        max_int = np.max(valid_intensities) * 100 # Cálculo de la intensidad máxima
        
        # Mapa de calor
        heatmap = np.zeros((h, w), dtype=np.float32)
        heatmap[mask_bool] = intensity_full[mask_bool]
        
    else:
        mean_int, max_int = 0.0, 0.0
        heatmap = np.zeros((h, w), dtype=np.float32)
    
    return mean_int, max_int, heatmap

def craft_contours(final_mask, contour_mode):
    
    """
    Busca los contornos existentes en la máscara binaria de segmentación del ICG.

    Extrae los contornos de la máscara de segmentación del ICG (Verde de Indocianina),
    permitiendo seleccionar entre dos modos de detección:
    - Modo EXTERNOS: Detecta únicamente los contornos externos de las regiones de interés
    - Modo COMPLETO: Detecta tanto contornos externos como internos (incluye
    cavidades y agujeros dentro de las regiones)

    Args:
        final_mask (MatLike): Máscara final de la segmentación del ICG.
            Debe ser una imagen binaria donde los píxeles con valor > 0
            representan las áreas con presencia de ICG.
        contour_mode (str): Modo de cálculo de contornos. Puede ser:
            - "EXTERNOS": Solo contornos externos de las regiones
            - "COMPLETO": Contornos externos e internos (todas las jerarquías)

    Returns:
        list: Lista de contornos a dibujar. Cada contorno es un vector de puntos
        (numpy array) que define la polilínea del contorno detectado.
    """
    
    mode = cv2.RETR_EXTERNAL if contour_mode == 0 else cv2.RETR_CCOMP # Contornos de las regiones verdes mediante
                                                                                        # una máscara binaria donde:
                                                                                        # - RETR_EXTERNAL solo considera contornos externos
                                                                                        # - CHAIN_APPROX_SIMPLE solo considera los puntos útiles
                                                                                        # de cada contorno
                                                                                        # - RETR_CCOMP considera contornos externos e internos
    contours, _ = cv2.findContours(final_mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 15] # Eliminar contornos pequeños
    
    return contours

@staticmethod
def process_icg(roi_data, image, lower_green, upper_green, darkness, lighting, 
                        saturation_dk, saturation_lg, contour_mode):
    
    """
    Procesa y analiza el ICG de la zona de interés indicada.

    Este paso enmascara los puntos de color útiles para el análisis y calcula
    los contornos que forman en fluorescente. Además, calcula los índices de
    intensidad máxima y media, así como el mapa de calor de la ROI especificada.

    Args:
        roi_data: Datos de la región de interés.
            - (x, y, w, h): Proporciones del ROI
            - id_roi: Identificador del ROI (1 o 2)
            - roi_image: Imagen original seccionada con las proporciones del ROI
        image: Imagen original completa (para imagen fija aplicar CLAHE)
        lower_green: Límite inferior del rango de verdes permitidos en formato HSV
        upper_green: Límite superior del rango de verdes permitidos en formato HSV
        darkness: Límite de valores oscuros a considerar (para el canal V)
        lighting: Límite de valores claros a considerar (para el canal V)
        saturation_dk: Límite de tonos saturados oscuros a considerar (para el canal S)
        saturation_lg: Límite de tonos saturados claros a considerar (para el canal S)
        contour_mode: Tipo de contornos a calcular (EXTERNO o COMPLETO)

    Returns:
        Tuple:
            - id_roi: Identificador del ROI (1 o 2)
            - mean_int: Intensidad media ponderada del ICG procesado
            - max_int: Intensidad máxima calculada del ICG procesado
            - contours: Lista de contornos del ICG procesado
            - contour_mode: Modo de dibujo de contornos ("EXTERNO" o "COMPLETO")
            - roi: Proporciones de la región de interés (x, y, w, h)
            - segmentation: Imagen segmentada del ICG procesado
            - updated_heatmap: Mapa de calor de intensidades

    Nota:
        Se muestra el ICG segmentado del ROI dibujado junto a los
        contornos sobre el display principal. Los valores de procesamiento
        y el modo de contorno se dibujan en los márgenes exteriores
    """
                    
    roi, id_roi, roi_process = roi_data # Obtenemos cada celda de la tupla de datos del ROI
    x, y, w, h = roi # Proporciones del ROI
    roi_process = equalizerCLAHE(image, False, None, None) # Ecualizador CLAHE
    roi_process = roi_process[y:y+h, x:x+w]
    
    hsv_roi = cv2.cvtColor(roi_process, cv2.COLOR_BGR2HSV) # Convierte la ROI a espacio de color HSV (Hue, Saturation, Value) ya que este formato 
                                                    # es mejor para la detección y segmentación de colores, en este caso, el color verde
                                                    
    _, s_channel, v_channel = cv2.split(hsv_roi) # Separa los canales (h,s,v)
    
    hsv_roi = cv2.medianBlur(hsv_roi, 5) # Filtro de mediana (en imágenes quirúrquicas suele ir mejor que gaussiano)
                                                               
    icg_mask = cv2.inRange(hsv_roi, lower_green, upper_green) # Máscara binaria que permite aislar solo las zonas verdes de la ROI mediante
                                                                    # un rango "lower_green–upper_green" de verdes

    # Máscara de filtrado de Value (brillo) y Saturation (saturación)
    mask_light = (v_channel > lighting) & (s_channel < saturation_lg) # Enmascara los valores claros de verdes y suprime los reflejos
    mask_dark = (v_channel > darkness) & (s_channel > saturation_dk) # Enmascara los valores oscuros de verdes y suprime las sombras
    mask_light_dark = (mask_dark & ~mask_light).astype('uint8') * 255 # Unión de las máscaras de claros y oscuros
                                                                    
    final_mask = cv2.bitwise_and(icg_mask, mask_light_dark) # Unión de las máscaras resultantes

    segmentation = cv2.bitwise_and(roi_process, roi_process, mask=final_mask) # Imagen resultante del ICG enmascarado
    
    # Prueba para ver los verdes positivos
        # visual_icg = roi.copy()
        # visual_icg[final_mask == 255] = (0, 255, 0)
        # cv2.imshow("ICG Results", visual_icg)
    
    mean_int, max_int, updated_heatmap = calc_int(final_mask, v_channel, s_channel, h, w) # Calcular intensidad media e intensidad máxima
    
    contours = craft_contours(final_mask, contour_mode) # Obtener contornos que forman el ICG
    
    return (id_roi, mean_int, max_int, contours, contour_mode, roi, segmentation, updated_heatmap) # Devolvemos los datos de procesamiento

@staticmethod
def process_icg_gpu(roi_data, image, lower_green, upper_green, darkness, lighting, 
                        saturation_dk, saturation_lg, filters1, filters2, contour_mode):
    
    """
    Procesa y analiza el ICG de la zona de interés indicada utilizando GPU.

    Esta función realiza el procesamiento por GPU del ICG (Verde de Indocianina)
    en la región de interés especificada. El proceso incluye:
    - Enmascaramiento de puntos de color útiles para el análisis
    - Cálculo de contornos fluorescentes
    - Determinación de índices de intensidad máxima y media
    - Mapa de calor de la segmentación realizada

    Args:
        roi_data (tuple): Datos de la región de interés que contiene:
            - (x, y, w, h): Proporciones del ROI
            - id_roi (int): Identificador del ROI (1 o 2)
            - roi_image (MatLike): Imagen original seccionada con las proporciones del ROI
        image (MatLike): Imagen original completa. Para imagen fija, se debe aplicar CLAHE
            previamente.
        lower_green (np.ndarray): Límite inferior del rango de verdes permitidos en formato HSV
        upper_green (np.ndarray): Límite superior del rango de verdes permitidos en formato HSV
        darkness (int): Límite de valores oscuros a considerar para el canal V
        lighting (int): Límite de valores claros a considerar para el canal V
        saturation_dk (int): Límite de tonos saturados oscuros a considerar para el canal S
        saturation_lg (int): Límite de tonos saturados claros a considerar para el canal S
        filters1 (tuple): Objetos y filtros para preprocesar la ROI_1:
            - Stream1 y Stream2
            - CLAHE
            - Filtro mediana
        filters2 (tuple): Objetos y filtros para preprocesar la ROI_2:
            - Stream3 y Stream4
            - CLAHE
            - Filtro mediana
        contour_mode (int): Tipo de contornos a calcular:
            - EXTERNO: Solo contornos externos
            - COMPLETO: Contornos externos e internos

    Returns:
        tuple:
            - id_roi (str): Identificador del ROI ("1" o "2")
            - mean_int (float): Intensidad media ponderada del ICG procesado
            - max_int (float): Intensidad máxima calculada del ICG procesado
            - contours (Sequence[MatLike]): Contornos del ICG procesado
            - contour_mode (str): Modo de dibujo de contornos ("EXTERNO" o "COMPLETO")
            - roi (tuple): Proporciones de la región de interés (x, y, w, h)
            - segmentation (MatLike): Imagen segmentada del ICG procesado
            - updated_heatmap: Mapa de calor de intensidades

    Note:
        Se muestra el ICG segmentado del ROI dibujado junto a los contornos
        sobre el display principal. Los valores de procesamiento (intensidad máxima
        y media) y el modo de contorno se dibujan en los márgenes exteriores
        (superiores e inferiores) del ROI procesado.
    """
    
    roi, id_roi, roi_process = roi_data # Obtenemos cada celda de la tupla de datos del ROI
    x, y, w, h = roi # Proporciones del ROI

    # Seleccionamos los filtros en base al identificador de la región de interés a procesar
    if id_roi == 1:
        stream1 = filters1[0]
        stream2 = filters1[1]
        clahe = filters1[2]
        median_filter = filters1[3]
    else:
        stream1 = filters2[0]
        stream2 = filters2[1]
        clahe = filters2[2]
        median_filter = filters2[3]

    roi_process = equalizerCLAHE(image, True, stream=stream1, clahe=clahe) # Ecualizador CLAHE (en GPU)
    roi_process = roi_process[y:y+h, x:x+w]

    # Obtenemos los canales V y S (desde CPU) para no obtener los modificados en GPU
    hsv_cpu = cv2.cvtColor(roi_process, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv_cpu)

    # Cargar imagen en GPU
    gpu_roi = cv2.cuda_GpuMat()
    gpu_roi.upload(roi_process, stream=stream1)

    hsv_roi = cv2.cuda.cvtColor(gpu_roi, cv2.COLOR_BGR2HSV, stream=stream1) # Convierte (en GPU) la ROI a espacio de color HSV (Hue, Saturation, Value) ya que este formato
                                                                        # es mejor para la detección y segmentación de colores, en este caso, el color verde

    h_channel = cv2.cuda_GpuMat(hsv_roi.size(), cv2.CV_8UC1)
    s_channel = cv2.cuda_GpuMat(hsv_roi.size(), cv2.CV_8UC1)
    v_channel = cv2.cuda_GpuMat(hsv_roi.size(), cv2.CV_8UC1)
    cv2.cuda.split(hsv_roi, [h_channel, s_channel, v_channel]) # Separa (en GPU) los canales (h,s,v)

    # Filtro de mediana (en GPU) (en imágenes quirúrquicas suele ir mejor que gaussiano)
    h_median = median_filter.apply(h_channel, stream=stream1)
    s_median = median_filter.apply(s_channel, stream=stream1)
    v_median = median_filter.apply(v_channel, stream=stream1)

    hsv_filtered = cv2.cuda_GpuMat(hsv_roi.size(), cv2.CV_8UC3)
    cv2.cuda.merge([h_median, s_median, v_median], hsv_filtered, stream=stream1) # Volvemos al espacio BGR (en GPU) tras filtrar

    lower = tuple(int(a) for a in lower_green)
    upper = tuple(int(a) for a in upper_green)
    icg_mask = cv2.cuda.inRange(hsv_filtered, lower, upper, stream=stream1) # Máscara binaria que permite aislar solo las zonas verdes de la ROI mediante
                                                                        # un rango "lower_green–upper_green" de verdes (en GPU)

    # Reserva de comparadores de Value (brillo) y Saturation (saturación) (en GPU)
    v_thresh_light = cv2.cuda_GpuMat(v_channel.size(), cv2.CV_8UC1)
    v_thresh_light.setTo(lighting)
    s_thresh_light = cv2.cuda_GpuMat(s_channel.size(), cv2.CV_8UC1)
    s_thresh_light.setTo(saturation_lg)
    v_thresh_dark = cv2.cuda_GpuMat(v_channel.size(), cv2.CV_8UC1)
    v_thresh_dark.setTo(darkness)
    s_thresh_dark = cv2.cuda_GpuMat(s_channel.size(), cv2.CV_8UC1)
    s_thresh_dark.setTo(saturation_dk)

    # Enmascara los valores claros de verdes y suprime los reflejos
    mask_v_light = cv2.cuda.compare(v_channel, v_thresh_light, cv2.CMP_GT, stream=stream2)
    mask_v_dark  = cv2.cuda.compare(v_channel, v_thresh_dark, cv2.CMP_GT, stream=stream2)
    mask_s_light = cv2.cuda.compare(s_channel, s_thresh_light, cv2.CMP_LT, stream=stream2)
    mask_s_dark  = cv2.cuda.compare(s_channel, s_thresh_dark, cv2.CMP_GT, stream=stream2)

    # Enmascara los valores oscuros de verdes y suprime las sombras
    mask_light = cv2.cuda.bitwise_and(mask_v_light, mask_s_light, stream=stream2)
    mask_dark  = cv2.cuda.bitwise_and(mask_v_dark, mask_s_dark, stream=stream2)

    mask_light_dark = cv2.cuda.bitwise_and(mask_dark, cv2.cuda.bitwise_not(mask_light, 
                    stream=stream2), stream=stream2) # Unión de las máscaras de claros y oscuros
    stream2.waitForCompletion()
    final_mask_gpu = cv2.cuda.bitwise_and(icg_mask, mask_light_dark, stream=stream2) # Unión de las máscaras resultantes

    final_mask = final_mask_gpu.download() # Descarga de GPU a CPU
    segmentation = cv2.bitwise_and(roi_process, roi_process, mask=final_mask) # Imagen resultante del ICG enmascarado

    # Prueba para ver los verdes positivos
    # visual_icg = roi.copy()
    # visual_icg[final_mask == 255] = (0, 255, 0)
    # cv2.imshow("ICG Results", visual_icg)
    
    mean_int, max_int, updated_heatmap = calc_int(final_mask, v, s, h, w) # Calcular intensidad media e intensidad máxima
    
    contours = craft_contours(final_mask, contour_mode) # Obtener contornos que forman el ICG
    
    return (id_roi, mean_int, max_int, contours, contour_mode, roi, segmentation, updated_heatmap) # Devolvemos los datos de procesamiento