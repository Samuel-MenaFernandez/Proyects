import cv2
import numpy as np
import time
import ctypes
from ROI import ROI
from processing import *
from tracking import *
from graph import Graph
from functools import partial
from concurrent.futures import ThreadPoolExecutor

class ICGProcessor:
    def __init__(self, files: list, mod_cap, type_cap):
        
        """
        Constructor de la clase ICGProcessor.

        Inicializa una nueva instancia del procesador de ICG, configurando los
        componentes necesarios para el procesamiento de imágenes o video.

        Args:
            files (list): Lista de rutas de archivos a procesar. Puede contener
                rutas a imágenes o archivos de video.
            mod_cap (bool): Bandera que indica si se está en modo captura (True)
                o modo local (False)
            type_cap (VideoCapture): Objeto capturador inicializado según lo indicado
                por el usuario, o None si se optó por modo local sin captura.

        Returns:
            None: El constructor no retorna valor explícito. Realiza las siguientes
            operaciones de inicialización:
                - Muestra el primer archivo de la lista de rutas
                - Inicializa los valores predeterminados para el procesamiento del ICG
                - Establece los parámetros necesarios para el tracking de ROIs
                - Crea dos objetos de tipo ROI y uno de tipo Graph
                - Configura los parámetros de dibujado y de control para los ROI
                - Establece el modo de ejecución (CPU TOTAL o CPU/GPU) así como sus objetos de
                procesamiento necesarios
        """      
        
        # Pantalla
        #ctypes.windll.user32.SetProcessDPIAware()
        self.user32 = ctypes.windll.user32
        self.screensize = self.user32.GetSystemMetrics(0), self.user32.GetSystemMetrics(1) # Tamaño de pantalla
        
        # Modo CPU o Modo GPU
        count = cv2.cuda.getCudaEnabledDeviceCount() # Números de dispositivos GPU NVIDIA disponibles en el equipo
        # print(count)
        
        if count > 0:
            # mode = 0
            mode = int(input("Modo ejecución:\n CPU (0) o GPU (1) "))
            if mode == 1:
                self.process_mode = True # Bandera para el modo de procesado (en GPU)
                self.frame_skip = 2
                # Objetos de procesado para ROI1 (en GPU)
                self.stream1 = cv2.cuda_Stream()
                self.stream2 = cv2.cuda_Stream()
                self.clahe1_gpu = cv2.cuda.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)) # clipLimit para determinar cuánto contraste aplicar                                                                # tileGridSize para definir las regiones de la ecualización local
                self.median1_filter_gpu = cv2.cuda.createMedianFilter(cv2.CV_8UC1, 3)
                # Objetos de procesado para ROI2 (en GPU)
                self.stream3 = cv2.cuda_Stream()
                self.stream4 = cv2.cuda_Stream()
                self.clahe2_gpu = cv2.cuda.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)) # clipLimit para determinar cuánto contraste aplicar
                                                                # tileGridSize para definir las regiones de la ecualización local
                self.median2_filter_gpu = cv2.cuda.createMedianFilter(cv2.CV_8UC1, 3)
                print("Ejecución en GPU")
            else:
                self.process_mode = False # Bandera para el modo de procesado (en CPU)
                print("Ejecución en CPU")
        else:
            self.process_mode = False # Bandera para el modo de procesado (en CPU)
            print("Ejecución en CPU")
            
        # Gráfica
        self.last_update_graph1 = 0 # Contador de actualización de gráfica ROI1
        self.last_update_graph2 = 0 # Contador de actualización de gráfica ROI2
        
        # Captura de procesamiento (archivos locales o capturadora)
        self.files = files # Rutas de archivos
        self.current_index = 0 # Archivo a processar (el primero al inicializarse)
        self.mod_cap = mod_cap # Bandera para el modo de vídeo (captura o local)
        self.type_cap = type_cap # Capturador existente (o no) para procesamiento (en vídeos)
        self.resize_mode = False # Bandera de reescalado (en ciertos casos)
        self.load_current_file() # Cargar archivo/captura a procesar
        
        # Procesamiento ICG
        self.lower_green = np.array([25, 20, 30]) # Límite inferior del rango de verdes permitidos en formato HSV
        self.upper_green = np.array([85, 255, 255]) # Límite superior del rango de verdes permitidos en formato HSV
        self.darkness = 40 # Limite de valores oscuros a considerar (para el canal V)
        self.lighting = 250 # Limite de valores claros a considerar (para el canal V)
        self.saturation_dk = 60 # Limite de tonos saturados oscuros a considerar (para el canal S)
        self.saturation_lg = 155 # Limite de tonos saturados claros a considerar (para el canal S)
        #self.contour_mode = 1 # Modo de contornos (COMPLETO)
        self.contour_mode = 0  # Modo de contornos (EXTERNOS)
        self.futures_process = [] # Lista de ejecuciones de hilos de procesamiento
        self.futures_tracking = [] # Lista de ejecuciones de hilos de tracking
        self.executor_process = ThreadPoolExecutor(max_workers=2) # Abrir executor de hilos de procesamiento
        self.executor_tracking = ThreadPoolExecutor(max_workers=2) # Abrir executor de hilos de tracking
        self.workers = 0 # Reseteo de hilos (hijos)
        self.pause = False # Bandera de pausado (para videos)
        self.capvid = True # Bandera de captura (para videos)
                
        # ROIs
        self.roi1 = ROI() # Región de interés AZUL (la del clic izquierdo)
        self.roi2 = ROI() # Región de interés NARANJA (la del clic derecho)
        self.roi1_process_time = 0 # Tiempo de procesamiento (desde que es dibujado) ROI1
        self.last_intmean1 = -1 # Intensidad media ponderada obtenida anteriormente de ROI1
        self.last_intmax1 = -1 # Intensidad máxima obtenida anteriormente de ROI1
        self.jump_counter1 = 0 # Contador de confirmación de cambio brusco ocurrido en ROI1
        self.valid1 = 0 # Contador de confirmación de intensidad válida en ROI1
        self.valid2 = 0 # Contador de confirmación de intensidad válida en ROI2
        self.roi2_process_time = 0 # Tiempo de procesamiento (desde que es dibujado) ROI2
        self.last_intmean2 = -1 # Intensidad media ponderada obtenida anteriormente de ROI2
        self.last_intmax2 = -1 # Intensidad máxima obtenida anteriormente de ROI2
        self.jump_counter2 = 0 # Contador de confirmación de cambio brusco ocurrido en ROI2
        self.threshold_int = 0.05 # Umbral para el rango de cambio de intensidad 
        self.drawingIzq = False # Bandera para el dibujado del ROI1 
        self.drawingDer = False # Bandera para el dibujado del ROI2 
        self.ix, self.iy = -1, -1 # Posiciones del cursor en ventana
        
        # Tracking (reset parámetros)
        self.reset_tracking(1)
        self.reset_tracking(2)
                                   
    def load_current_file(self):
        
        """
        Carga el archivo seleccionado según el índice especificado.

        Selecciona un archivo a partir de un índice que determina
        qué celda de una lista de rutas debe cargarse. Las rutas corresponden
        a archivos ubicados en un directorio previamente especificado.

        El comportamiento varía según el tipo de archivo:
        - Para video: Inicializa el capturador de video, se reinicia las variables
        auxiliares, se ajusta la ejecución según las propiedades del video
        - Para imagen: Carga la imagen fija directamente

        Returns:
            None: La función no retorna valor explícito. Configura internamente
            el formato de ejecución según el tipo de archivo seleccionado
            (video o imagen fija).
        """
        
        file = self.files[self.current_index] # Guardamos la ruta del archivo indicado en ese instante
        if file.suffix == ".mp4" or file.suffix == ".m4v" or self.mod_cap: # Archivos .mp4 o .m4v (videos)
            self.lost1 = False # Bandera de perdida de intensidad para ROI1
            self.lost2 = False # Bandera de perdida de intensidad para ROI2
            ##################
            self.tracking = False # Bandera de trackeo (para videos)
            self.validation = False # Bandera de moodo de trackeo (simple o con validaciones) (para videos)
            self.tracking_lost1 = False # Bandera de perdida de trackeo de ROI1
            self.tracking_lost2 = False # Bandera de perdida de trackeo de ROI2
            ##################
            self.graph = Graph() # Gráfica de Tiempo-Intensidad
            self.grafics = False # Bandera de gráficos (para videos)
            ##################
            if self.mod_cap: # Modo captura
                self.cap = self.type_cap # Instanciando el captudador indicado previamente por el usuario
                self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # Resolución (en ancho) del video
                self.fps = self.cap.get(cv2.CAP_PROP_FPS) # FPS del capturador
                if self.fps == 0.0:
                    self.fps = 33.0
                print(f"Cámara | FPS: {self.fps}")
            else: # Modo local
                if hasattr(self, 'cap') and self.cap and self.type_cap is None: # Liberar video
                    self.cap.release()
                self.cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG) # Creación del capturador local tomando la ruta del archivo
                self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # Resolución (en ancho) del video
                self.fps = self.cap.get(cv2.CAP_PROP_FPS) # FPS del capturador
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Fotogramas totales del video
                ##################
                print(f"Video: {file.name} | FPS: {self.fps} | Frames: {self.total_frames}")
            self.format = 0 # Bandera para el tipo de archivo a procesar (para videos)
            ##################
            self.frame_count = 0 # Contador de fotogramas procesados (para videos)
            self.frame_skip = 1 # Divisor de procesados de fotogramas (para videos)
            self.frame_time = 1.0 / self.fps # Tiempo de procesado de fotogramas (para videos)
            self.start_time = time.time() # Instante de comienzo de procesamiento por archivo (para videos)
            ##################
            self.resize_mode = False # Bandera de reescalado (para videos)
            if self.process_mode and (self.width >= 1920): # Para resoluciones mayores de 1080p, denegar uso de gráfica (USAR CPU) y reescalar imagen
                self.resize_mode = True
                self.frame_skip = 3 # Mayor divisor de procesado para GPU
            elif self.width > 1920 or self.fps > 35.0: # Para resoluciones mayores de 1080p o de mayor tasa de frames, denegar reescalar imagen
                self.resize_mode = True
            
        else: # Archivos .jpg (imagen)
            self.image = cv2.imread(str(file)) # Mostrar la imagen captada
            self.display_img = self.image.copy() # Almacemos en el display la copia original de la imagen
            self.format = 1 # Bandera para el tipo de archivo a procesar (para imagen)
            self.tracking = None # Sin tracking en imagen fija
            self.resize_mode = False # Sin reescalado en imagen fja
            self.graph = None
            self.wait = 1
            print(f"Imagen: {file.name}")
            
    def reset_tracking(self, id_roi):
        
        """
        Reinicia todos los elementos asociados al trackeo de ROIs.
        
        Args:
            id_roi (int): Identificador del ROI (1 o 2)

        Returns:
            None: No retorna ningún valor. Opera eliminando completamente
            los parámetros y objetos del ROI referenciado.
        """
        
        if id_roi == 1:
            self.tracker1 = None
            self.tracking_time1 = 0 # Tiempo de tracking (desde que se pulsa F) ROI1
            self.tracking_time1_prev = 0 # Tiempo de tracking para referencia anterior (desde que se pulsa F) ROI1
            self.disttracking1 = None # Proporciones de referencia de ROI1
            self.hist1 = None # Histograma HS de referencia de ROI1
            self.hist1_prev = None # Histograma HS de referencia anterior de ROI1
            self.lbp1 = None # Histograma LBP de referencia de ROI1
            self.lbp1_prev = None # Histograma LBP de referencia anterior de ROI1
            self.desc1 = None # Descriptores SIFT de ROI1
            self.desc1_prev = None # Descriptores SIFT anterior de ROI1
            self.tracking_counter1 = 0 # Contador de perdida de trackeo de ROI1
            self.valid_counter1 = 0 # Contador de validación de trackeo de ROI1
            self.recovery_counter1 = 0 # Contador de recuperación de trackeo de ROI1
        else:
            self.tracker2 = None
            self.tracking_time2 = 0 # Tiempo de tracking (desde que se pulsa F) ROI2
            self.tracking_time2_prev = 0 # Tiempo de tracking para referencia anterior (desde que se pulsa F) ROI2
            self.disttracking2 = None # Proporciones de referencia de ROI2
            self.hist2 = None # Histograma HS de referencia de ROI2
            self.hist2_prev = None # Histograma HS de referencia anterior de ROI2
            self.lbp2 = None # Histograma LBP de referencia de ROI2
            self.lbp2_prev = None # Histograma LBP de referencia anterior de ROI2
            self.desc2 = None # Descriptores SIFT de ROI2
            self.desc2_prev = None # Descriptores SIFT anterior de ROI2
            self.tracking_counter2 = 0 # Contador de perdida de trackeo de ROI2
            self.valid_counter2 = 0 # Contador de validación de trackeo de ROI2
            self.recovery_counter2 = 0 # Contador de recuperación de trackeo de ROI2
                       
    def delete_roi(self, id_roi):
    
        """
        Elimina todas las regiones de interés activas y especificadas, así
        como sus elementos asociados.

        Realiza una limpieza completa de las regiones de interés (ROI)
        actualmente activas, incluyendo:
        - Los objetos ROI en memoria
        - Las ventanas de procesamiento asociadas
        - Los gráficos y visualizaciones resultantes de cada ROI
        
        Args:
            id_roi (int): Identificador del ROI (1 o 2)

        Returns:
            None: No retorna ningún valor. Opera eliminando completamente
            los ROI existentes del sistema.
        """
        
        if self.roi1.Existe() and (id_roi == 0 or id_roi == 1): # Si existe ROI1, reinciar acumuladores, contadores, objetos (ROI1 y Graph (subplot de ROI1))
            self.roi1.eliminarROI() # Borramos las proporciones del ROI_1 existente
            
            # Processing
            self.roi1_process_time = 0 # Tiempo de procesamiento (desde que es dibujado) ROI1
            self.last_intmean1 = -1 # Intensidad media ponderada obtenida anteriormente de ROI1
            self.last_intmax1 = -1 # Intensidad máxima obtenida anteriormente de ROI1
            self.jump_counter1 = 0 # Contador de confirmación de cambio brusco ocurrido en ROI1
            self.valid1 = 0 # Contador de confirmación de intensidad válida en ROI1
                        
            # Tracking
            self.reset_tracking(1)
            
            # Gráfica
            if self.graph is not None:
                if not self.roi2.Existe() and self.graph.exist_graph(1):
                    self.graph.destroy_graph(1)
                    self.last_update_graph1 = 0
                    try:
                        cv2.destroyWindow("Grafica ICG")
                    except cv2.error:
                        pass
                
            try:
                cv2.destroyWindow("ICG Results: 1")
            except cv2.error:
                pass
            try:
                cv2.destroyWindow("HM Results: 1")
            except cv2.error:
                pass
            
        if self.roi2.Existe() and (id_roi == 0 or id_roi == 2): # Si existe ROI2, reinciar acumuladores, contadores, objetos (ROI2 y Graph (subplot de ROI2))
            self.roi2.eliminarROI() # Borramos las proporciones del ROI_2 existente
            
            # Processing
            self.roi2_process_time = 0 # Tiempo de procesamiento (desde que es dibujado) ROI2
            self.last_intmean2 = -1 # Intensidad media ponderada obtenida anteriormente de ROI2
            self.last_intmax2 = -1 # Intensidad máxima obtenida anteriormente de ROI2
            self.jump_counter2 = 0 # Contador de confirmación de cambio brusco ocurrido en ROI2
            self.valid2 = 0 # Contador de confirmación de intensidad válida en ROI2
            
            # Tracking
            self.reset_tracking(2)
            
            # Gráfica
            if self.graph is not None:
                if not self.roi1.Existe() and self.graph.exist_graph(2):
                    self.graph.destroy_graph(2)
                    self.last_update_graph2 = 0
                    try:
                        cv2.destroyWindow("Grafica ICG")
                    except cv2.error:
                        pass
            try:
                cv2.destroyWindow("ICG Results: 2")
            except cv2.error:
                pass
            try:
                cv2.destroyWindow("HM Results: 2")
            except cv2.error:
                pass
        
    def mouse_callback(self, event, x, y, flags, param):
        
        """
        Callback de eventos de mouse para la selección de regiones de interés.

        Invocada por OpenCV cada vez que ocurre un evento de mouse en la ventana
        principal del display. Maneja la interacción del usuario para dibujar y seleccionar
        regiones de interés (ROI) donde se procesará el ICG.

        La asignación de botones es la siguiente:
        - Clic izquierdo: Controla el ROI izquierdo/azul (roi_1)
        - Clic derecho: Controla el ROI derecho/naranja (roi_2)

        Eventos gestionados:
        - Pulsar clic izquierdo/derecho: Inicia el dibujo del ROI (creación)
        - Soltar clic izquierdo/derecho: Finaliza el dibujo del ROI (eliminación)
        - Mover cursor: Actualiza la visualización y el tamaño del ROI en tiempo real (dibujado)

        Args:
            event (int): Tipo de evento de mouse (OpenCV event code).
                Ejemplos: cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONUP, cv2.EVENT_MOUSEMOVE
            x (int): Coordenada X actual del mouse en píxeles dentro del display
            y (int): Coordenada Y actual del mouse en píxeles dentro del display
            flags: Parámetro no utilizado (reservado por OpenCV)
            param: Parámetro no utilizado (reservado por OpenCV)

        Returns:
            None: No retorna valor explícito. Opera creando y actualizando las regiones
            de interés (ROI) dibujadas por el usuario para el posterior procesamiento del ICG.
        """
        
        # --- ROI del CLIC IZQUIERDO ---
        
        if event == cv2.EVENT_LBUTTONDOWN: # Sucede cuando clicamos el botón izquierdo el ratón
            if not self.drawingDer:
                self.drawingIzq = True # Proceso de dibujar ACTIVADO
                self.ix, self.iy = x, y # Coordenadas actuales del ratón al comenzar el dibujo
                if self.roi1.Existe(): # Si existe ROI_1 queremos borrarlo para generar uno nuevo
                    if self.roi2.Existe(): # Si existe ROI_2 queremos borrar el display solo la zona donde se encuentra ROI_1
                        self.display_img = refresh(self.roi1.getShape(), self.image, self.display_img)
                        self.delete_roi(1) # Reiniciamos variables auxiliares (y objetos)
                        x, y, w, h = self.roi2.getShape()
                        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 165, 255), 3) # Dibujamos ROI_2 por si ha sido borrado
                    else: # Sino existe ROI_2 podemos refrescar por el display completo
                        self.display_img = self.image.copy()
                        self.delete_roi(1) # Reiniciamos variables auxiliares (y objetos)
                else: # Sino existe ROI_2, no hace falta borrar nada y podemos resfrecar el display por completo
                    if self.roi2.Existe():
                        b = 5 # Grosor de refresco
                        x, y, w, h = self.roi2.getShape() # Cogemos las proporciones del roi seleccionado
                        self.display_img[0:y-b, :] = self.image[0:y-b, :].copy() # Refrescar parte superior
                        self.display_img[y+h+b:, :] = self.image[y+h+b:, :].copy() # Refrescar parte inferior
                        self.display_img[y-b:y+h+b, 0:x-b] = self.image[y-b:y+h+b, 0:x-b].copy() # Refrescar lateral izquierdo
                        self.display_img[y-b:y+h+b, x+w+b:] = self.image[y-b:y+h+b, x+w+b:].copy() # Refrescar lateral derecho
                    else:
                        self.display_img = self.image.copy() # Refresca TODA la imagen

        elif event == cv2.EVENT_LBUTTONUP: # Sucede cuando soltamos el botón izquierdo el ratón
            if not self.drawingDer:
                self.drawingIzq = False # Proceso de dibujar DESACTIVADO
                
                h_img, w_img = self.image.shape[:2]

                # Clamp de coordenadas actuales del ratón (mantener dentro cursor dentro de la imagen)
                x = max(0, min(x, w_img - 1))
                y = max(0, min(y, h_img - 1))
                self.ix = max(0, min(self.ix, w_img - 1))
                self.iy = max(0, min(self.iy, h_img - 1))
                
                # Calcular dimensiones finales del ROI creado
                nx, ny = min(self.ix, x), min(self.iy, y) # Esquina superior izquierda del rectángulo
                nw, nh = abs(self.ix - x), abs(self.iy - y) # Ancho y Alto del rectángulo en píxeles
                
                if not self.roi2.estaDentro(x,y) or (nw > 5 and nh > 5): # Sino está el punto dentro de un ROI existente
                    if(nw > 5 and nh > 5): # Si su tamaño es ideal para ser un ROI
                        self.roi1.construirROI([nx,ny,nw,nh])
                        if self.graph is not None:
                            self.graph.create_graph("ROI 1 - Intensidad ICG", 1)
                        # Elementos para tracking con validación
                        self.hist1 = compute_histogram(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.hist1_prev = self.hist1
                        self.lbp1 = compute_lbp(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.lbp1_prev = self.lbp1
                        _, self.desc1 = compute_sift(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.desc1_prev = self.desc1
                        self.roi1_process_time = time.time() # Instante de comienzo de procesado de ROI1
                        self.lost1 = False
                        if self.format == 0 and self.tracking: # Reiniciamos tracking del ROI1
                            self.tracking_lost1 = False
                            self.tracking_time1 = time.time()
                            self.tracking_time1_prev = time.time()
                            self.tracker1 = cv2.TrackerCSRT_create()
                            self.tracker1.init(self.image, (nx,ny,nw,nh))
                            self.disttracking1 = (nx, ny, nw, nh)
                    else:
                        self.delete_roi(1) # Reiniciamos variables auxiliares (y objetos)
                        cv2.circle(self.display_img, (nx, ny), 2, (255, 255, 0), 1) # Clic pequeño se dibuja un circulo (cian)
            
        # --- ROI del CLIC DERECHO ---
        
        elif event == cv2.EVENT_RBUTTONDOWN: # Sucede cuando clicamos el botón derecho el ratón
            if not self.drawingIzq:
                self.drawingDer = True # Proceso de dibujar ACTIVADO
                self.ix, self.iy = x, y # Coordenadas actuales del ratón al comenzar el dibujo
                if self.roi2.Existe(): # Si existe ROI_2 queremos borrarlo para generar uno nuevo
                    if self.roi1.Existe(): # Si existe ROI_1 queremos borrar el display solo la zona donde se encuentra ROI_2
                        self.display_img = refresh(self.roi2.getShape(), self.image, self.display_img)
                        self.delete_roi(2) # Reiniciamos variables auxiliares (y objetos)
                        x, y, w, h = self.roi1.getShape()
                        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255, 0, 0), 3) # Dibujamos ROI_1 por si ha sido borrado
                    else: # Sino existe ROI_1 podemos refrescar por el display completo
                        self.display_img = self.image.copy()
                        self.delete_roi(2) # Reiniciamos variables auxiliares (y objetos)
                else: # Sino existe ROI_2, no hace falta borrar nada y podemos resfrecar el display por completo
                    if self.roi1.Existe():
                        b = 5
                        x, y, w, h = self.roi1.getShape() # Cogemos las proporciones del roi seleccionado
                        self.display_img[0:y-b, :] = self.image[0:y-b, :].copy()           # Refrescar parte superior
                        self.display_img[y+h+b:, :] = self.image[y+h+b:, :].copy()         # Refrescar parte inferior
                        self.display_img[y-b:y+h+b, 0:x-b] = self.image[y-b:y+h+b, 0:x-b].copy()   # Refrescar lateral izquierdo
                        self.display_img[y-b:y+h+b, x+w+b:] = self.image[y-b:y+h+b, x+w+b:].copy() # Refrescar lateral derecho
                    else:
                        self.display_img = self.image.copy() 
                    
        elif event == cv2.EVENT_RBUTTONUP: # Sucede cuando soltamos el botón derecho el ratón
            if not self.drawingIzq:
                self.drawingDer = False # Proceso de dibujar DESACTIVADO
                
                h_img, w_img = self.image.shape[:2]

                # Clamp de coordenadas actuales del ratón (mantener dentro cursor dentro de la imagen)
                x = max(0, min(x, w_img - 1))
                y = max(0, min(y, h_img - 1))
                self.ix = max(0, min(self.ix, w_img - 1))
                self.iy = max(0, min(self.iy, h_img - 1))
                
                # Calcular dimensiones finales del ROI creado
                nx, ny = min(self.ix, x), min(self.iy, y) # Esquina superior izquierda del rectángulo
                nw, nh = abs(self.ix - x), abs(self.iy - y) # Ancho y Alto del rectángulo en píxeles
                
                if not self.roi1.estaDentro(x,y) or (nw > 5 and nh > 5): # Sino está el punto dentro de un ROI existente
                    if(nw > 5 and nh > 5): # Si su tamaño es ideal para ser un ROI
                        self.roi2.construirROI([nx,ny,nw,nh])
                        if self.graph is not None:
                            self.graph.create_graph("ROI 2 - Intensidad ICG", 2)
                        # Elementos para tracking con validación
                        self.hist2 = compute_histogram(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.hist2_prev = self.hist2
                        self.lbp2 = compute_lbp(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.lbp2_prev = self.lbp2
                        _, self.desc2 = compute_sift(self.image[ny:ny+nh, nx:nx+nw].copy())
                        self.desc2_prev = self.desc2
                        self.roi2_process_time = time.time() # Instante de comienzo de procesado de ROI1
                        self.lost2 = False
                        if self.format == 0 and self.tracking: # Reiniciamos tracking del ROI2
                            self.tracker2 = cv2.TrackerCSRT_create()
                            self.tracker2.init(self.image, (nx,ny,nw,nh))
                            self.disttracking2 = (nx, ny, nw, nh)
                            self.tracking_lost2 = False
                            self.tracking_time2 = time.time()
                            self.tracking_time2_prev = time.time()
                    else:
                        self.delete_roi(2) # Reiniciamos variables auxiliares (y objetos)
                        cv2.circle(self.display_img, (nx, ny), 2, (0, 255, 255), 1) # Clic pequeño se dibuja un circulo (amarillo)
            
        # --- Mostramos el ROI formado hasta el momento mientras arrastras el ratón (en cada instante) ---
        
        elif event == cv2.EVENT_MOUSEMOVE: # Sucede cuando movemos el cursor del ratón
            if self.drawingIzq:
                temp_img = self.display_img.copy()
                cv2.rectangle(temp_img, (self.ix, self.iy), (x, y), (255,255,0), 1) # Cian
                cv2.imshow("Captura ICG", temp_img)
            elif self.drawingDer:
                temp_img = self.display_img.copy()
                cv2.rectangle(temp_img, (self.ix, self.iy), (x, y), (0,255,255), 1) # Amarillo
                cv2.imshow("Captura ICG", temp_img)
                       
    def call_process(self):
        
        """
        Crea la función de procesamiento según el modo de ejecución instanciado.

        Configura y retorna el pipeline de procesamiento apropiado (en partial)
        según si el sistema está ejecutándose en modo CPU o GPU.

        Returns:
            None: No retorna ningún valor explícito. Configura internamente el pipeline
            de procesamiento con los parámetros correspondientes al modo de ejecución
            seleccionado.
        """
        
        if self.process_mode: # Modo GPU
            process_args = partial(
                process_icg_gpu,
                image=self.image,
                lower_green=self.lower_green,
                upper_green=self.upper_green,
                darkness=60,
                lighting=self.lighting,
                saturation_dk=self.saturation_dk,
                saturation_lg=100,
                filters1=(self.stream1, self.stream2, self.clahe1_gpu, self.median1_filter_gpu), # Filtros GPU de ROI1
                filters2=(self.stream3, self.stream4, self.clahe2_gpu, self.median2_filter_gpu), # Filtros GPU de ROI2
                contour_mode=self.contour_mode,
            )
            
        else: # Modo CPU
            process_args = partial(
                process_icg,
                image=self.image,
                lower_green=self.lower_green,
                upper_green=self.upper_green,
                darkness=self.darkness,
                lighting=self.lighting,
                saturation_dk=self.saturation_dk,
                saturation_lg=self.saturation_lg,
                contour_mode=self.contour_mode,
            )
        return process_args
                  
    def draw_results(self, results):
        
        """
        Dibuja en el display los resultados obtenidos del procesamiento del ICG
        para una de sus regiones de interés activas.

        Visualiza los resultados del análisis de ICG (Verde de Indocianina)
        correspondientes a la ROI especificada. La visualización incluye:
        - Contornos calculados (completos o solo externos)
        - Intensidades emitidas por el ICG (máxima y media ponderada)
        - Modo de trackeo activado (simple o con validaciones)
        - Ventana secundaria con el ICG segmentado (segmentación ICG, mapa de calor)
        - Evaluación de metricas (curva tiempo-intensidad)

        Args:
            results (tuple): Resultados del procesamiento del ICG que contiene:
                - id_roi (int): Identificador del ROI (1 o 2)
                - mean_int (float): Intensidad media ponderada del ICG
                - max_int (float): Intensidad máxima del ICG
                - contours (list[MatLike]): Lista de contornos del ICG
                - contour_mode (str): Modo de dibujo ("external" o "complete")
                - roi (tuple): Proporciones del ROI (x, y, w, h)
                - segmentation (MatLike): Imagen segmentada del ICG

        Returns:
            None: La función no retorna valor explícito. Opera mostrando y
            dibujando los siguientes elementos en el display:
                - Contornos del ICG sobre la imagen original
                - Texto con intensidades media y máxima
                - Modo de tracking activo
                - Imagen segmentada en ventana secundaria
                - Gráfica de métricas obtenidas
        """
        
        for result in results:
            if result is None:
                continue
                
            id_roi, mean_int, max_int, contours, contour_mode, (x, y, w, h), segmentation, heatmap = result # Obtenemos cada celda de la tupla de resultados del ROI
            
            if contour_mode == 0:
                cv2.drawContours(self.display_img[y:y+h, x:x+w], contours, -1, (0, 0, 255), 2) # Dibujar los contornos externos formados dentro del ROI sobre 
                                                                                        # el display principal
                cv2.putText(self.display_img, "EXT", (x+w-37, y+h+22), # Situado en la esquina inferior derecha
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                cv2.drawContours(self.display_img[y:y+h, x:x+w], contours, -1, (0, 0, 255), 1) # Dibujar los contornos externos e internos formados dentro del ROI
                                                                                        # sobre el display principal
                cv2.putText(self.display_img, "FULL", (x+w-45, y+h+22), # Situado en la esquina inferior derecha
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
            if self.tracking is not None:
                if self.validation and self.tracking: # Para tracking con validación
                    cv2.putText(self.display_img, "TRACKING (V)", (x+5, y+h+20), # Situado en la esquina inferior izquierda
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                elif not self.validation and self.tracking: # Para tracking simple
                    cv2.putText(self.display_img, "TRACKING (S)", (x+5, y+h+20), # Situado en la esquina inferior izquierda
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
            #print(f"Contornos detectados: {len(contours)}")
            
            # Mostrar estados y valores en pantalla
            cv2.putText(self.display_img, f"x{mean_int:.1f}%", (x, y-10), # Situado en la esquina superior izquierda
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1) # Intensidad media ponderada (amarilla)
            cv2.putText(self.display_img, f">{max_int:.1f}%", (x, y-25), # Situado en la esquina superior izquierda por encima del anterior
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1) # Intensidad máxima (rosa)
            
            # Visualizar segmentación del ICG
            heatmap_norm = np.clip(heatmap * 255, 0, 255).astype(np.uint8) # Normalización lineal (mínimo útil -> 0 máximo -> 255)
            heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET) # Aplicar mapa de color JET
            mask_3channel = np.stack([heatmap > 1e-6] * 3, axis=2) # Máscara de 3 canales para aplicar fondo negro
            heatmap_color = heatmap_color * mask_3channel.astype(np.uint8) # Aplicar fondo negro sobre mapa a color
            heatmap_color = cv2.resize(heatmap_color, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR) # Reescalar x1.5 para mejor visualización
            segmentation = cv2.resize(segmentation, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST) # Reescalar x1.5 para mejor visualización
            results_icg = np.vstack([segmentation, heatmap_color]) # Concatenar segmentación + mapa de calor
            
            con_h, con_w = results_icg.shape[:2]
            screen_w, screen_h = self.screensize # Proporciones de pantalla
            
            if id_roi == 1 and self.roi1.Existe():
                current_graph_time = time.time() - self.roi1_process_time
                if self.format == 0:
                    if current_graph_time - self.last_update_graph1 >= 1 and not self.pause and self.grafics: # Cada 1seg (sin actualizarse), mostramos métricas de ROI1
                        graph = self.graph.update_graph(id_roi, max_int, current_graph_time) # Mostrar gráfica tiempo-intensidad del ICG para ROI_1
                        if graph is not None:
                            graph = cv2.cvtColor(graph, cv2.COLOR_RGBA2RGB)
                            graph = cv2.cvtColor(graph, cv2.COLOR_RGB2BGR)
                            cv2.imshow("Grafica ICG", graph)
                        self.last_update_graph1 = current_graph_time
                if con_w > screen_w or con_h > screen_h: # Si entra la concatenación completa de segmentación, mostramos tal formato
                    cv2.imshow("ICG Results: 1", segmentation) # Muestra del ROI_1 segmentado con los colores del ICG de la imagen original
                    cv2.imshow("HM Results: 1", heatmap_color) # Muestra del ROI_1 mapeado con los colores de calor de la imagen original
                else:
                    cv2.imshow("ICG Results: 1", results_icg) # Muestra del ROI_1 segmentado y mapeado con los colores de calor de la imagen original
            elif id_roi == 2 and self.roi2.Existe(): 
                current_graph_time = time.time() - self.roi2_process_time
                if self.format == 0:
                    if current_graph_time - self.last_update_graph2 >= 1.3 and not self.pause and self.grafics: # Cada 1seg (sin actualizarse), mostramos métricas de ROI2
                        graph = self.graph.update_graph(id_roi, max_int, current_graph_time) # Mostrar gráfica tiempo-intensidad del ICG para ROI_2
                        if graph is not None or not self.roi1.Existe():
                            graph = cv2.cvtColor(graph, cv2.COLOR_RGBA2RGB)
                            graph = cv2.cvtColor(graph, cv2.COLOR_RGB2BGR)
                            cv2.imshow("Grafica ICG", graph)
                        self.last_update_graph2 = current_graph_time
                if con_w > screen_w or con_h > screen_h: # Si entra la concatenación completa de segmentación, mostramos tal formato
                    cv2.imshow("ICG Results: 2", segmentation) # Muestra del ROI_2 segmentado con los colores del ICG de la imagen original
                    cv2.imshow("HM Results: 2", heatmap_color) # Muestra del ROI_2 mapeado con los colores de calor de la imagen original
                else:
                    cv2.imshow("ICG Results: 2", results_icg) # Muestra del ROI_2 segmentado y mapeado con los colores de calor de la imagen original
               
    def run(self):
        
        """
        Ejecuta el programa principal con dos modos de operación: video e imagen fija.

        Implementa el flujo principal de ejecución del sistema de procesamiento de ICG,
        adaptando su comportamiento según el tipo de entrada seleccionado.

        Modos de ejecución:

        1. Modo Video (concurrente):
        - Hilo principal: Trazado y dibujado de regiones de interés (ROI)
        - Dos hilos independientes: Procesamiento del ICG para cada ROI (roi_1 y roi_2)
        - Dos hilos independientes: Trackeo cada ROI (roi_1 y roi_2)
        - Controlador de perdida ante cambios bruscos y no captación de intensidad
        - Controlador de tracking ante perdida de visión o elementos superpuestos

        2. Modo Imagen Fija (secuencial):
        - Sin concurrencia (ejecución en un solo hilo)
        - Procesamiento exhaustivo sin restricciones de tiempo

        Adicionalmente, se captura las pulsaciones de teclas definidas para
        controlar la ejecución (ej: carga de archivos, cambio de modo, activar
        funcionalidades,...).

        Returns:
            None: No retorna valor explícito. Gestiona el ciclo principal
            del programa hasta que el usuario finaliza la ejecución (o
            el video finaliza).
        """
        
        cv2.namedWindow("Captura ICG", cv2.WINDOW_GUI_NORMAL) # Display principal
        cv2.setWindowProperty("Captura ICG", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Situarla en el frente
        hwnd = self.user32.FindWindowW(None, "Captura ICG")
        if hwnd:
            self.user32.ShowWindow(hwnd, 1)
            self.user32.BringWindowToTop(hwnd)
            self.user32.SetForegroundWindow(hwnd)
        cv2.setMouseCallback("Captura ICG", self.mouse_callback) # Gestor de eventos del ratón
        
        print(" =========== SISTEMA DE ANÁLISIS Y PROCESAMIENTO ICG ===========")
        print(" CONTROLES :")
        print("1. Arrastra el ratón para seleccionar la zona de interés (Clic izquierdo y Clic derecho para dibujar cada ROI, respectivamente).")
        print("2. 'R' para resetear las funcionalidades y los ROIs.")
        print("3. 'A' para pasar al archivo anterior.")
        print("4. 'D' para pasar al archivo siguiente.")
        print("5. 'S' para cambiar de modo (captura en tiempo real|local). Esta función SOLO está disponible si previamente se ha indicado modo captura (1)")
        print("6. 'E' para mostrar solo los contornos exteriores de las regiones de interes activas.")
        print("7. 'T' para mostrar los contornos completos (exteriores e interiores) de las regiones de interes activas.")
        print("8. 'G' para mostrar la gráfica de tiempo-intensidad (dibujar previamente ROI).")
        print("9. 'C' para detener el procesamiento de datos (rectángulo de color negro).")
        print("10. 'F' para activar la función de tracking.")
        print("11. 'V' para activar el modo de tracking (simple o con validación).")
        print("12. 'SPACE' para pausar el video capturado.")
        print("13. 'ESC' para salir del programa System-ICG.")
        
        i = 0 # Archivo cargado actualmente
        i_prev = -1 # Archivo cargado previamente
        
        while True:
            if self.format == 0 and not self.pause: # Ejecución de video (con concurrencia y con mejoría de filtros)
                if not self.pause:
                    ret, self.image = self.cap.read() # Captura del frame actual del video
                    if not ret:
                        i_prev = i
                        self.current_index = i
                        self.delete_roi(0) # Borrado de ROIs
                        self.load_current_file() # Carga del archivo correspondiente
                        self.futures_process = [] # Reseteo de procesos de procesamiento
                        self.futures_tracking = [] # Reseteo de procesos de tracking
                        self.workers = 0 # Reseteo de hilos (hijos)
                        _, self.image = self.cap.read()
                    if self.resize_mode: # Aplicar reescalado si es necesario
                        scale = 0.5
                        self.image = cv2.resize(self.image, None, fx=scale, fy=scale)
                    self.display_img = self.image.copy() # Muestra del frame actual en el display
                                   
                # Ajustar ejecución y procesado a la duración del vídeo
                self.current_time = time.time() # Instante actual
                video_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                real_time = self.current_time - self.start_time
                delay = video_time - real_time
                if 0 < delay < 0.15: # Margen de delay
                    time.sleep(delay)
                    
                # print(f"Modo video")
                
                # --- PROCESAMIENTO ICG ---
                 
                if (self.roi1.Existe() or self.roi2.Existe()) and not self.drawingDer and not self.drawingIzq: # Si existe algún ROI y no se está dibujando
                    if self.frame_count % self.frame_skip == 0: # NO procesar ROIs en cada frame (ahorra CPU) sino en tasa de procesamiento fijada
                       
                        if self.tracking:
                            if self.roi1.Existe():
                                if not self.tracking_lost1:
                                    if self.current_time - self.tracking_time1 >= 1.25 and not self.lost1:
                                        print("Resfrescando validaciones de ROI1")
                                        x, y, w, h = self.roi1.getShape()
                                        print([x, y, w, h])
                                        self.hist1 = compute_histogram(self.image[y:y+h, x:x+w].copy())
                                        self.disttracking1 = (x, y, w, h)
                                        self.lbp1 = compute_lbp(self.image[y:y+h, x:x+w].copy())
                                        _, self.desc1 = compute_sift(self.image[y:y+h, x:x+w].copy())
                                        self.tracking_time1 = time.time()
                                    elif self.lost1:
                                        self.tracking_time1 = time.time()
                                    if self.current_time - self.tracking_time1_prev >= 7.0 and not self.lost1:
                                        print("Resfrescando validaciones previas de ROI1")
                                        x, y, w, h = self.roi1.getShape()
                                        print([x, y, w, h])
                                        self.hist1_prev = compute_histogram(self.image[y:y+h, x:x+w].copy())
                                        self.disttracking1 = (x, y, w, h)
                                        self.lbp1_prev = compute_lbp(self.image[y:y+h, x:x+w].copy())
                                        _, self.desc1_prev = compute_sift(self.image[y:y+h, x:x+w].copy())
                                        self.tracking_time1_prev = time.time()
                                    elif self.lost1:
                                        self.tracking_time1_prev = time.time()
                            if self.roi2.Existe():
                                if not self.tracking_lost2:
                                    if self.current_time - self.tracking_time2 >= 1.25 and not self.lost2:
                                        print("Resfrescando validaciones de ROI2")
                                        x, y, w, h = self.roi2.getShape()
                                        print([x, y, w, h])
                                        self.hist2 = compute_histogram(self.image[y:y+h, x:x+w].copy())
                                        self.disttracking2 = (x, y, w, h)
                                        self.lbp2 = compute_lbp(self.image[y:y+h, x:x+w].copy())
                                        _, self.desc2 = compute_sift(self.image[y:y+h, x:x+w].copy())
                                        self.tracking_time2 = time.time()
                                    elif self.lost2:
                                        self.tracking_time2 = time.time()
                                    if self.current_time - self.tracking_time2_prev >= 7.0 and not self.lost2:
                                        print("Resfrescando validaciones previas de ROI2")
                                        x, y, w, h = self.roi2.getShape()
                                        print([x, y, w, h])
                                        self.hist2_prev = compute_histogram(self.image[y:y+h, x:x+w].copy())
                                        self.disttracking2 = (x, y, w, h)
                                        self.lbp2_prev = compute_lbp(self.image[y:y+h, x:x+w].copy())
                                        _, self.desc2_prev = compute_sift(self.image[y:y+h, x:x+w].copy())
                                        self.tracking_time2_prev = time.time()
                                    elif self.lost2:
                                        self.tracking_time2_prev = time.time()
                                        
                        # --------------------------------------------------------------------------------------------------------------------------------
                        
                        roi_tasks = [] # Lista de tareas de procesamiento a guardar
                        tracking_tasks = [] # Lista de tareas de tracking a guardar
                        rois = int(self.roi1.Existe()) + int(self.roi2.Existe())
                        if rois == 1:
                            self.workers = 2
                        elif rois == 2:
                            self.workers = 4
                        
                        # Cada tarea de procesamiento contiene:
                            # - posición del ROI
                            # - identificador
                            # - imagen del ROI
                        # Cada tarea de tracking contiene:
                            # - identificador y posición original del ROI
                            # - objeto tracker CRST
                            # - proporciones referencias válidas y proporciones actuales
                            # - Histogramas HS válidos de referencia (reciente y tardía)
                            # - Histogramas LBP válidos de referencia (reciente y tardía)
                            # - Descriptores SIFT válidos de referencia (reciente y tardía)
                            # - Contadores de pérdida y de recuperación fallida
                            # - Contador de validación
                        if self.roi1.Existe() and self.roi1.getW() > 5 and self.roi1.getH() > 5:
                            x, y, w, h = self.roi1.getShape()
                            roi_img = self.image[y:y+h, x:x+w].copy() # Extraer ROI_1 (desde la esquina superior izquierda, cogemos
                                              # su tamaño [ancho |w| y alto|h|] en dicho punto
                                              # Filas: desde y hasta y+h
                                              # Columnas: desde x hasta x+w)
                            roi_tasks.append(((x,y,w,h), 1, roi_img)) # Tarea para procesar el ROI1
                            if self.tracking:
                                tracking_tasks.append(((1, self.roi1.getBboxInit()), self.tracker1, (self.disttracking1, self.roi1.getShape()), (self.hist1,
                                                        self.hist1_prev), (self.lbp1, self.lbp1_prev), (self.desc1, self.desc1_prev),
                                                       [self.tracking_counter1, self.recovery_counter1], self.valid_counter1)) # Tarea para trackear el ROI1

                        if self.roi2.Existe() and self.roi2.getW() > 5 and self.roi2.getH() > 5:
                            x, y, w, h = self.roi2.getShape()
                            roi_img = self.image[y:y+h, x:x+w].copy() # Extraer ROI_2 (desde la esquina superior izquierda, cogemos
                                              # su tamaño [ancho |w| y alto|h|] en dicho punto
                                              # Filas: desde y hasta y+h
                                              # Columnas: desde x hasta x+w)
                            roi_tasks.append(((x,y,w,h), 2, roi_img)) # Tarea para procesar el ROI2
                            if self.tracking:
                                tracking_tasks.append(((2, self.roi2.getBboxInit()), self.tracker2, (self.disttracking2, self.roi2.getShape()), (self.hist2,
                                                        self.hist2_prev), (self.lbp2, self.lbp2_prev), (self.desc2, self.desc2_prev),
                                                       [self.tracking_counter2, self.recovery_counter2], self.valid_counter2)) # Tarea para trackear el ROI2
                                
                        # --- EJECUCIÓN DE TAREAS (DE PROCESAMIENTO Y DE TRACKING) ---
                                    
                        new_process = [] # Lista temporal para guardar futures de procesamiento que siguen ejecutándose
                        
                        for fut in self.futures_process:
                            if fut.done(): # Si el hilo ha acabado obtenemos sus resultados para dibujarlos
                                result = fut.result()
                                
                                # --- CONTROLADOR DE INTENSIDAD ---
                                
                                roi_id_process = result[0]
                                mean_int = result[1]
                                max_int = result[2]
                                
                                if self.capvid:
                                    if roi_id_process == 1:      
                                        if (max_int < 10 or mean_int < 7): # No hay suficiente ICG
                                            if not self.lost1:
                                                self.lost1 = True
                                                self.time_lost1 = self.current_time
                                        else:
                                            if self.last_intmax1 == -1:
                                                self.last_intmax1 = max_int
                                            if self.last_intmean1 == -1:
                                                self.last_intmean1 = mean_int

                                            diff_max = abs(max_int - self.last_intmax1) / max(self.last_intmax1, 1e-6) # Diferencia de intensidades máximas entre fotogramas
                                            diff_mean = abs(mean_int - self.last_intmean1) / max(self.last_intmean1, 1e-6) # Diferencia de intensidades medias ponderadas entre fotogramas
                                                    
                                            if (diff_max > self.threshold_int or diff_mean > self.threshold_int) and \
                                                    not self.validation : # ¿Hay cambios bruscos?
                                                self.jump_counter1 += 1
                                                print(f"ROI {roi_id_process}: Cb: {self.jump_counter1}")
                                                if self.jump_counter1 > 3: # ¿Se puede considerar que, efectivamente, es un cambio brusco?
                                                    self.lost1 = True
                                                    self.time_lost1 = self.current_time
                                                    self.jump_counter1 = 0
                                                    self.last_intmax1 = -1
                                                    self.last_intmean1 = -1
                                            else:
                                                if not self.tracking_lost1:
                                                    self.valid1 += 1
                                                    print(f"ROI {roi_id_process}: v: {self.valid1}")
                                                    if self.valid1 > 3:
                                                        self.lost1 = False
                                                        self.valid1 = 0
                                                        print(f"ROI {roi_id_process}: INTENSIDAD ACEPTADA")

                                        if self.lost1:
                                            time_lost1 = self.current_time - self.time_lost1 # ¿Lleva perdido mucho tiempo?
                                            print(f"ROI {roi_id_process}: INTENSIDAD PERDIDA")
                                            if time_lost1 >= 5:
                                                hm, wm = self.image.shape[:2]
                                                roi_w, roi_h = self.roi1.getW(), self.roi1.getH()

                                                # Centrar ROI en la imagen para ayudar a encontrar el ICG
                                                xc = max(0, (wm - roi_w) // 2)
                                                yc = max(0, (hm - roi_h) // 2)
                                                roi_w = min(roi_w, wm - xc)
                                                roi_h = min(roi_h, hm - yc)
                                                if not self.validation:
                                                    self.roi1.setShape(xc, yc, roi_w, roi_h) # Actualizar objeto ROI
                                                    if self.tracking:
                                                        self.tracker1 = cv2.TrackerCSRT_create()
                                                        self.tracker1.init(self.image, (xc, yc, roi_w, roi_h))

                                                self.time_lost1 = self.current_time
                                                self.jump_counter1 = 0
                                                print(f"ROI {roi_id_process}: INTENSIDAD REINICIADA")
                                        else:
                                            # Sí hay ICG y no hay cambios bruscos
                                            if not self.tracking_lost1:
                                                self.last_intmax1 = max_int
                                                self.last_intmean1 = mean_int
                                                self.draw_results([result])
                                            
                                    if roi_id_process == 2:      
                                        if (max_int < 10 or mean_int < 7): # No hay suficiente ICG
                                            if not self.lost2:
                                                self.lost2 = True
                                                self.time_lost2 = self.current_time
                                        else:
                                            if self.last_intmax2 == -1:
                                                self.last_intmax2 = max_int
                                            if self.last_intmean2 == -1:
                                                self.last_intmean2 = mean_int

                                            diff_max = abs(max_int - self.last_intmax2) / max(self.last_intmax2, 1e-6) # Diferencia de intensidades máximas entre fotogramas
                                            diff_mean = abs(mean_int - self.last_intmean2) / max(self.last_intmean2, 1e-6) # Diferencia de intensidades medias ponderadas entre fotogramas
                                                    
                                            if (diff_max > self.threshold_int or diff_mean > self.threshold_int) and \
                                                    not self.validation: # ¿Hay cambios bruscos?
                                                self.jump_counter2 += 1
                                                print(f"ROI {roi_id_process}: Cb: {self.jump_counter2}")
                                                if self.jump_counter2 > 3: # ¿Se puede considerar que, efectivamente, es un cambio brusco?
                                                    self.lost2 = True
                                                    self.time_lost2 = self.current_time
                                                    self.jump_counter2 = 0
                                                    self.last_intmax2 = -1
                                                    self.last_intmean2 = -1
                                            else:
                                                if not self.tracking_lost2:
                                                    self.valid2 += 1
                                                    print(f"ROI {roi_id_process}: v: {self.valid2}")
                                                    if self.valid2 > 3:
                                                        self.lost2 = False
                                                        self.valid2 = 0
                                                        print(f"ROI {roi_id_process}: INTENSIDAD ACEPTADA")

                                        if self.lost2:
                                            time_lost2 = self.current_time - self.time_lost2 # ¿Lleva perdido mucho tiempo?
                                            print(f"ROI {roi_id_process}: INTENSIDAD PERDIDA")
                                            if time_lost2 >= 5:
                                                hm, wm = self.image.shape[:2]
                                                roi_w, roi_h = self.roi2.getW(), self.roi2.getH()

                                                # Centrar ROI en la imagen para ayudar a encontrar el ICG
                                                xc = max(0, (wm - roi_w) // 2)
                                                yc = max(0, (hm - roi_h) // 2)
                                                roi_w = min(roi_w, wm - xc)
                                                roi_h = min(roi_h, hm - yc)
                                                if not self.validation:
                                                    self.roi2.setShape(xc, yc, roi_w, roi_h)  # Actualizar objeto ROI
                                                    if self.tracking:
                                                        self.tracker2 = cv2.TrackerCSRT_create()
                                                        self.tracker2.init(self.image, (xc, yc, roi_w, roi_h))

                                                self.time_lost2 = self.current_time
                                                self.jump_counter2 = 0
                                                print(f"ROI {roi_id_process}: INTENSIDAD REINICIADA")
                                        else:
                                            # Sí hay ICG y no hay cambios bruscos
                                            if not self.tracking_lost2:
                                                self.last_intmax2 = max_int
                                                self.last_intmean2 = mean_int
                                                self.draw_results([result])
                            else:
                                new_process.append(fut) # Si el hilo de procesamiento no ha acabado, lo mantenemos ejecutándose en la lista temporal
                        self.futures_process  = new_process # Se actualiza la lista de ejecuciones activas de procesamiento
                        
                        process_args = self.call_process() # Creamos una función parcial con los parámetros fijos
                        if roi_tasks:
                            for task in roi_tasks:
                                if len(self.futures_process) < self.workers:
                                    future = self.executor_process.submit(process_args, task) # Ejecuta process_icg en otros hilos (dos ROI - dos hilos)
                                    self.futures_process.append(future) # Lo guardamos en esta lista de ejecuciones sin finalizar para no detener la ejecución principal
                        
                        # --------------------------------------------------------------------------------------------------------------------------------
                                                        
                        if tracking_tasks and self.tracking:
                            for roi, tracker, bbox, hist, lbp, desc, counter, valid in tracking_tasks:
                                # Ejecuta tracking_task en otros hilos (dos ROI - dos hilos)
                                if len(self.futures_tracking) < self.workers:
                                    future = self.executor_tracking.submit(tracking_task, tracker, self.image, roi, bbox, hist, lbp, desc, counter,
                                                                           valid, self.validation)
                                    self.futures_tracking.append(future) # Lo guardamos en esta lista de ejecuciones sin finalizar para no detener la ejecución principal
                                    
                        new_tracking = [] # Lista temporal para guardar futures de tracking que siguen ejecutándose
                        
                        for fut in self.futures_tracking:
                            if fut.done():
                                result = fut.result()    
                                
                                # --- CONTROLADOR DE TRACKING Y VALIDACIÓN ---
                                
                                if self.capvid:
                                    roi_id, success, bbox, counter, valid, recovery = result
                                    print(f"[ROI {roi_id}] success={success}, recovery={recovery}, counter={counter}, valid={valid}")
                                    if success:
                                        x,y,w,h = [int(v) for v in bbox]
                                        if roi_id == 1 and self.roi1.Existe():
                                            self.roi1.setShape(x,y,w,h)
                                            if self.validation:
                                                if recovery is True:
                                                    self.tracker1 = cv2.TrackerCSRT_create()
                                                    self.tracker1.init(self.image, (x,y,w,h))
                                                    self.tracking_time1 = time.time()
                                                    self.tracking_time1_prev = time.time()
                                                    self.recovery_counter1 = 0
                                                self.valid_counter1 = valid
                                                self.tracking_counter1 = counter
                                                if valid < 15 and counter > 6:  
                                                    self.tracking_lost1 = True
                                                else:
                                                    self.tracking_lost1 = False
                                            else:
                                                self.tracking_lost1 = False

                                        if roi_id == 2 and self.roi2.Existe():
                                            self.roi2.setShape(x,y,w,h)
                                            if self.validation:
                                                if recovery is True:
                                                    self.tracker2 = cv2.TrackerCSRT_create()
                                                    self.tracker2.init(self.image, (x,y,w,h))
                                                    self.tracking_time2 = time.time()
                                                    self.tracking_time2_prev = time.time()
                                                    self.recovery_counter2 = 0
                                                self.valid_counter2 = valid
                                                self.tracking_counter2 = counter
                                                if valid < 15 and counter > 6:  
                                                    self.tracking_lost2 = True
                                                else:
                                                    self.tracking_lost2 = False
                                            else:
                                                self.tracking_lost2 = False
                                    else:
                                        if roi_id == 1 and self.roi1.Existe():
                                            if self.validation:
                                                if recovery is False:
                                                    self.recovery_counter1 += 1
                                                self.tracking_counter1 = counter
                                                self.valid_counter1 = valid
                                            self.tracking_lost1 = True
                                                    
                                        if roi_id == 2 and self.roi2.Existe():
                                            if self.validation:
                                                if recovery is False:
                                                    self.recovery_counter2 += 1
                                                self.tracking_counter2 = counter
                                                self.valid_counter2 = valid
                                            self.tracking_lost2 = True   
                            else:
                                new_tracking.append(fut) # Si el hilo de tracking no ha acabado, lo mantenemos ejecutándose en la lista temporal       
                        self.futures_tracking = new_tracking # Se actualiza la lista de ejecuciones activas de tracking
                        
                # --------------------------------------------------------------------------------------------------------------------------------
                                
                # Dibujar bordes ROIs (para no borrarse en cada frame y mostrar los estados de los controladores)
                if self.roi1.Existe():
                    x, y, w, h = self.roi1.getShape()
                    if not self.lost1 and self.capvid:
                        if not self.tracking_lost1:
                            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255, 0, 0), 3) # Azul
                        else:
                            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255, 255, 255), 3) # Blanco
                    else:
                        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 0, 0), 3) # Negro
                if self.roi2.Existe():
                    x, y, w, h = self.roi2.getShape()
                    if not self.lost2 and self.capvid:
                        if not self.tracking_lost2:
                            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 165, 255), 3) # Naranja
                        else:
                            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255, 255, 255), 3) # Blanco
                    else:
                        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 0, 0), 3) # Negro
                
                elapsed = time.time() - self.start_time
                self.wait = max(1, int((self.frame_time - elapsed) * 1000))
                self.frame_count += 1
                
            else: # Ejecución de imagen fija (sin concurrencia y con mejoría de filtros)
                # print(f"Modo imagen")
                
                process_args = self.call_process()
                if not self.drawingDer and self.roi1.Existe() and self.roi1.getW() > 5 and self.roi1.getH() > 5:
                    x,y,w,h = self.roi1.getShape()
                    roi_img = self.image[y:y+h, x:x+w].copy() # Extraer ROI_1 (desde la esquina superior izquierda, cogemos
                                              # su tamaño [ancho |w| y alto|h|] en dicho punto
                                              # Filas: desde y hasta y+h
                                              # Columnas: desde x hasta x+w)
                    roi_data = ((x,y,w,h), 1, roi_img)
                    result1 = process_args(roi_data) # Procesamos la ROI_1 dibujada
                    self.draw_results([result1])
                    cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255, 0, 0), 3) # Azul
                if not self.drawingIzq and self.roi2.Existe() and self.roi2.getW() > 5 and self.roi2.getH() > 5:
                    x,y,w,h = self.roi2.getShape()
                    roi_img = self.image[y:y+h, x:x+w].copy() # Extraer ROI_2 (desde la esquina superior izquierda, cogemos
                                              # su tamaño [ancho |w| y alto|h|] en dicho punto
                                              # Filas: desde y hasta y+h
                                              # Columnas: desde x hasta x+w)
                    roi_data = ((x,y,w,h), 2, roi_img)
                    result2 = process_args(roi_data) # Procesamos la ROI_2 dibujada
                    self.draw_results([result2])
                    cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 165, 255), 3) # Naranja
                    
            # --- LECTURA Y RESPUESTA DE LAS TECLAS PULSADAS ---

            self.key = cv2.waitKey(self.wait) & 0xFF # Captura de la tecla pulsada
            
            if self.key == 27: # ESC
                break
            elif self.key == 32: # SPACE
                if self.format == 0: # Solo responder si el formato de ejecución es de video
                    self.pause = not self.pause # Activar/desactivar la pausa del video
                    if self.pause:
                        print("Video pausado")
                    else:
                        print("Video reanudado")
            elif (self.key == ord('d') or self.key == ord('D')) and not self.mod_cap: # Cambiar de archivo local hacia la derecha
                self.pause = False
                i_prev = i
                if(i+1 < len(files)):
                    i+=1
                else:
                    i = 0
            elif (self.key == ord('a') or self.key == ord('A')) and not self.mod_cap: # Cambiar de archivo local hacia la izquierda
                self.pause = False
                i_prev = i
                if(i-1 >= 0):
                    i-=1
                else:
                    i = len(files) - 1
            elif (self.key == ord('s') or self.key == ord('S')): # Cambiar de modo de vídeo (local o captura)
                if self.type_cap is not None: 
                    self.mod_cap = not self.mod_cap
                    self.pause = False
                    self.delete_roi(0) # Borrado de ROIs
                    self.load_current_file() # Carga del archivo correspondiente
                    self.futures_process = [] # Reseteo de procesos de procesamiento
                    self.futures_tracking = [] # Reseteo de procesos de tracking
                    self.workers = 0 # Reseteo de hilos (hijos)
                    if self.mod_cap:
                        print("Modo captura")
                    else:
                        print("Modo local")
                else:
                    print("Modo captura NO DISPONIBLE")
            elif self.key == ord('r') or self.key == ord('R'): # Reset total del procesamiento
                self.delete_roi(0) # Borrado de ROIs
                self.tracking = False
                self.validation = False
                self.display_img = self.image.copy()
            elif self.key == ord('e') or self.key == ord('E'): # Modo contornos externos
                self.contour_mode = 0
                if self.roi1.Existe():
                    nx, ny, nw, nh = self.roi1.getShape()
                    self.display_img = refresh(self.roi1.getShape(), self.image, self.display_img)
                    cv2.rectangle(self.display_img, (nx, ny), (nx+nw, ny+nh), (255, 0, 0), 3) # Azul
                if self.roi2.Existe():
                    nx, ny, nw, nh = self.roi2.getShape()
                    self.display_img = refresh(self.roi2.getShape(), self.image, self.display_img)
                    cv2.rectangle(self.display_img, (nx, ny), (nx+nw, ny+nh), (0, 165, 255), 3) # Naranja
                print("Modo externos")
            elif self.key == ord('t') or self.key == ord('T'): # Modo contornos externos e internos
                self.contour_mode = 1
                if self.roi1.Existe():
                    nx, ny, nw, nh = self.roi1.getShape()
                    self.display_img = refresh(self.roi1.getShape(), self.image, self.display_img)
                    cv2.rectangle(self.display_img, (nx, ny), (nx+nw, ny+nh), (255, 0, 0), 3) # Azul
                if self.roi2.Existe():
                    nx, ny, nw, nh = self.roi2.getShape()
                    self.display_img = refresh(self.roi2.getShape(), self.image, self.display_img)
                    cv2.rectangle(self.display_img, (nx, ny), (nx+nw, ny+nh), (0, 165, 255), 3) # Naranja
                print("Modo completo")
            elif self.key == ord('f') or self.key == ord('F'): # Función TRACKING
                if self.format == 0: # Solo responder si el formato de ejecución es de video
                    self.tracking = not self.tracking
                    self.tracking_lost1 = False
                    self.tracking_lost2 = False
                    if self.tracking:
                        if self.validation:
                            print("Tracking CON VALIDACION activado")                   
                        else:
                            print("Tracking SIN VALIDACION activado")
                        if self.roi1.Existe():
                            nx, ny, nw, nh = self.roi1.getShape()
                            self.tracker1 = cv2.TrackerCSRT_create()
                            self.tracker1.init(self.image, (nx,ny,nw,nh))
                        if self.roi2.Existe():
                            nx, ny, nw, nh = self.roi2.getShape()
                            self.tracker2 = cv2.TrackerCSRT_create()
                            self.tracker2.init(self.image, (nx,ny,nw,nh))
                    else:
                        print("Tracking desactivado")
                        self.reset_tracking(1)
                        self.reset_tracking(2)

            elif self.key == ord('v') or self.key == ord('V'): # Función TRACKING (modo validación)
                if self.format == 0: # Solo responder si el formato de ejecución es de video
                    self.validation = not self.validation
                    if self.validation:
                        print("Tracking CON VALIDACION considerado")
                        max_size = 160
                        min_size = 140
                        if self.roi1.Existe():
                            new_w = min(max(self.roi1.getW(), min_size), max_size)
                            new_h = min(max(self.roi1.getH(), min_size), max_size)
                            self.roi1.setSize(new_w, new_h)
                            self.tracking_time1 = time.time()
                            self.tracking_time1_prev = time.time()
                            nx, ny, nw, nh = self.roi1.getShape()
                            self.hist1 = compute_histogram(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.hist1_prev = self.hist1
                            self.disttracking1 = (nx, ny, nw, nh)
                            self.lbp1 = compute_lbp(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.lbp1_prev = self.lbp1
                            _, self.desc1 = compute_sift(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.desc1_prev = self.desc1
                        if self.roi2.Existe():
                            new_w = min(max(self.roi2.getW(), min_size), max_size)
                            new_h = min(max(self.roi2.getH(), min_size), max_size)
                            self.roi2.setSize(new_w, new_h)
                            self.tracking_time2 = time.time()
                            self.tracking_time2_prev = time.time()
                            nx, ny, nw, nh = self.roi2.getShape()
                            self.hist2 = compute_histogram(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.hist2_prev = self.hist2
                            self.disttracking2 = (nx, ny, nw, nh)
                            self.lbp2 = compute_lbp(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.lbp2_prev = self.lbp2
                            _, self.desc2 = compute_sift(self.image[ny:ny+nh, nx:nx+nw].copy())
                            self.desc2_prev = self.desc2
                    else:
                        print("Tracking SIN VALIDACION considerado")
            elif self.key == ord('g') or self.key == ord('G'): # Función GRÁFICA
                if self.format == 0: # Solo responder si el formato de ejecución es de video
                    self.grafics = not self.grafics
                    if self.grafics:
                        print("Gráfica activada")
                    else:
                        # Volver a divisor de fotogramas anterior
                        print("Gráfica desactivada")
                        self.last_update_graph1 = 0 # Contador de actualización de gráfica ROI1
                        self.last_update_graph2 = 0 # Contador de actualización de gráfica ROI2
                        try:
                            cv2.destroyWindow("Grafica ICG")
                        except cv2.error:
                            pass
            elif self.key == ord('c') or self.key == ord('C'): # Función CAPTURA
                if self.format == 0: # Solo responder si el formato de ejecución es de video
                    self.capvid = not self.capvid
                    if self.capvid:
                        print("Captura activada")
                        self.time_lost1 = time.time()
                        self.time_lost2 = time.time()
                    else:
                        print("Captura desactivada")
                
            # Cargar siguiente archivo
            if i_prev != i: # El archivo previo cargado es distinta a la actual a cargar
                i_prev = i
                self.current_index = i
                self.delete_roi(0) # Borrado de ROIs
                self.load_current_file() # Carga del archivo correspondiente
                self.futures_process = [] # Reseteo de procesos de procesamiento
                self.futures_tracking = [] # Reseteo de procesos de tracking
                self.workers = 0 # Reseteo de hilos (hijos)
            
            # Mostrar interfaz
            if self.format == 0:
                if self.mod_cap: # Interfaz CAPTURA
                    self.display_img = draw_ui_capture(self.display_img, self.validation, self.tracking, self.capvid, self.pause)
                else: # Interfaz VIDEO
                    self.display_img = draw_ui_video(self.display_img, self.type_cap, self.validation, self.tracking, self.capvid, self.pause)
            else: # Interfaz IMAGEN
                self.display_img = draw_ui_image(self.display_img, self.type_cap)
            
            cv2.imshow("Captura ICG", self.display_img) # Mostrar display

        self.executor_process.shutdown() # Cerrar executor de hilos de procesamiento
        self.executor_tracking.shutdown() # Cerrar executor de hilos de tracking
        cv2.destroyAllWindows() # Destruir todas las ventanas

if __name__ == "__main__":
    
    # Inicializa los elementos de ejecución necesarios del programa
    files, mod, cap = initModeExecution()
    try:
        #app = ICGProcessor(files, False, 0)
        app = ICGProcessor(files, mod, cap)
        app.run() # Ejecución del programa
    except Exception as e:
        print(f"Error: {e}")