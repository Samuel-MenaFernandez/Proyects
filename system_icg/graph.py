import matplotlib
from scipy.stats import linregress  
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class Graph:
    def __init__(self):
        
        """
        Constructor de la clase Graph.

        Inicializa una nueva instancia del objeto Graph, encargado de visualizar
        la evolución temporal de las intensidades de ICG en las regiones de interés
        activas.

        La gráfica generada muestra la relación tiempo-intensidad, permitiendo
        observar:
        - La curva de fluorescencia del ICG a lo largo del tiempo
        - Comparación entre diferentes ROIs (izquierda y derecha)
        - Tendencias y patrones de absorción del contraste

        Returns:
            None: Establece los párametos matplotlib necesarios para mostrar una gráfica
            tiempo-intensidad para cada una de las regiones de interés instanciadas. La
            figura se prepara para actualizaciones dinámicas durante la ejecución.
        """
        
        self.fig = None # Figura para representar la gráfica
        self.ax1 = None # Gráfica para ROI1
        self.ax2 = None # Gráfica para ROI2
        self.line1 = None # Línea de la gráfica para ROI1
        self.line2 = None # Línea de la gráfica para ROI2
        self.tiempos1 = [] # Instantes de tiempo de ROI1
        self.valores1 = [] # Intensidad máximas ROI1
        self.tiempos2 = [] # Instantes de tiempo de ROI2
        self.valores2 = [] # Intensidad máximas ROI2
        self.metrics1 = self.reset_metrics() # Métricas a None para ROI1
        self.metrics2 = self.reset_metrics() # Métricas a None para ROI2
            
    def reset_metrics(self):
        
        """
        Inicializa el diccionario de métricas a su estado por defecto.

        Restablece todas las métricas de evaluación para sus valores
        iniciales, preparando la estructura de datos para un nuevo análisis
        o para reiniciar la evaluación de una región de interés.

        Las métricas que se reinician incluyen:
            - fmax: Intensidad máxima de fluorescencia (None)
            - tmax: Tiempo hasta alcanzar la intensidad máxima (None)
            - t0: Tiempo inicial de aparición del ICG (None)
            - fmin: Intensidad mínimo de fluorescencia tras suceder fmax (None)
            - tmin: Tiempo hasta alcanzar la intensidad mínima tras suceder tmax (None)
            - slope_up: Pendiente de ascenso inicial (None)
            - slope_down: Pendiente de descenso o aclaramiento (None)
            - phase: Fase actual de la curva ('waiting')
            - fmax_point: Coordenadas (t, fmax) del punto de máxima intensidad (None)
            - t0_point: Coordenadas (t, v) del punto de inicio de inyección (None)
            - fmin_point: Coordenadas (t, fmin) del punto de mínima intensidad (None)

        Returns:
            dict[str, Any]: Diccionario con todas las métricas inicializadas
            a sus valores por defecto.
        """
    
        return {
            'fmax': None, 'tmax': None, 't0': None, 'fmin': None, 'tmin': None,
            'slope_up': None, 'slope_down': None, 'phase': 'waiting', 
            'fmax_point': None, 't0_point': None, 'fmin_point': None,
        }
        
    def create_graph(self, title, roi_id):
        
        """
        Crea una ventana con subplots y panel lateral de métricas para evaluación de ROIs.

        Se inicializa una ventana gráfica utilizando matplotlib que contiene:
        - Dos subplots (gráficas tiempo-intensidad) para visualizar la evolución
        de cada región de interés (roi_1 y roi_2)
        - Un panel lateral con métricas objetivas para la evaluación cuantitativa
        del ICG en cada ROI

        Nota:
            La distribución de la ventana se organiza en un grid (estructura tabular).

        Args:
            Title (str): Título principal de la ventana o subtítulo del subplot.
                Se utiliza para identificar la gráfica o la ventana completa.
            roi_id (int): Identificador de la región de interés (1 para ROI
                izquierdo, 2 para ROI derecho).

        Returns:
            None: Inicializa la figura (ventana) con la siguiente estructura:
                - Grid: Representación en forma de tabla con celdas organizadas
                - Subplot 1: Gráfica para ROI izquierdo (roi_1) configurada y etiquetada
                - Subplot 2: Gráfica para ROI derecho (roi_2) configurada y etiquetada
                - Panel lateral: Métricas de evaluación objetiva incluyendo:
                    - Fmax: Intensidad máxima de fluorescencia
                    - Tmax: Tiempo hasta alcanzar intensidad máxima
                    - T0: Tiempo inicial de aparición del ICG
                    - Fmin: Intensidad mínima de fluorescencia (tras Fmax)
                    - Tmin: Tiempo hasta alcanzar intensidad mínima (tras Tmax)
        """
        
        if self.fig is None:
            self.fig = plt.figure(figsize=(12, 6)) # Crear figura con grid con espacio para dos gráficas y el panel lateral
            self.gs = self.fig.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[1, 1], hspace=0.4) # Crear grid:
                                                                                # 2 filas de gráficos (ROI1 y ROI2),
                                                                                # 1 columna para panel lateral (métricas de regiones de interés)
            # Panel lateral de métricas (compartido en fila para ambos ROIs)
            self.metrics_ax = self.fig.add_subplot(self.gs[:, 1]) # Columna 1 para las métricas de las ROIs
            self.metrics_ax.axis('off') # Desactiva los ejes (líneas, marcas, etiquetas) del panel lateral de métricas
        
        # Subplots para las gráficas ROI1 y ROI2
        if self.line1 is None and roi_id == 1:
            self.ax1 = self.fig.add_subplot(self.gs[0, 0]) # ROI1 (Fila 0 Columna 0)        
            # Configurar subplot ROI1
            self.ax1.set_title(title) # Titulo de la gráfica de ROI1
            self.ax1.set_ylabel('Intensidad (%)') # Etiqueta en eje Y
            self.ax1.set_xlabel('Tiempo (segundos)') # Etiqueta en eje X
            self.ax1.set_ylim(0, 101) # Límite fijos (de 0 a 100) para valores de intensidad
            self.ax1.grid(True, alpha=0.3) # Cuadrícula con 0.3 de transpariencia
            # Colores personalizados [color, tamaño de línea, nombre de referencia]
            self.line1, = self.ax1.plot([], [], 'b-', linewidth=2, label='ROI 1 (Azul)')
            # Puntos especiales (puntos importantes en la evaluación) a mostrar en la gráfica [color, tamaño, marca, capa de dibujado, nombre de referencia]
            self.fmax_point1 = self.ax1.scatter([], [], c='red', s=100, zorder=5, label='Fmax') # Intensidad máxima alcanzada en ROI1
            self.tmax_point1 = self.ax1.scatter([], [], c='green', s=80, marker='^', zorder=5, label='_nolegend_') # Instante en el que se alcanza Fmax en ROI1
            self.t0_point1 = self.ax1.scatter([], [], c='purple', s=80, marker='v', zorder=5, label='t₀ (inyección)') # Instante (para ROI1) en el que se expande ICG (intensidad al 30%)
            self.fmin_point1 = self.ax1.scatter([], [], c='yellow', s=100, zorder=5, label='Fmin') # Intensidad mínima alcanzada (tras Fmax) en ROI1
            self.tmin_point1 = self.ax1.scatter([], [], c='green', s=80, marker='^', zorder=5, label='_nolegend_') # Instante en el que se alcanza Fmin (tras Tmax) en ROI1 
            self.ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='_nolegend_') # Líneas que referencian el 50% de intensidad del ICG para cada región de interés
            # Leyendas (expresa los símbolos que representan cada punto útil/importante en la gráfica) [posición en la celda del grid, tamaño de leyenda]
            self.ax1.legend(loc='upper left', fontsize=8)
        elif self.line2 is None and roi_id == 2:
            self.ax2 = self.fig.add_subplot(self.gs[1, 0]) # ROI2 (Fila 1 Columna 0)
            # Configurar subplot ROI2
            self.ax2.set_title(title) # Titulo de la gráfica de ROI2
            self.ax2.set_ylabel('Intensidad (%)') # Etiqueta en eje Y
            self.ax2.set_xlabel('Tiempo (segundos)') # Etiqueta en eje Y
            self.ax2.set_ylim(0, 101) # Límite fijos (de 0 a 100) para valores de intensidad
            self.ax2.grid(True, alpha=0.3) # Cuadrícula con 0.3 de transpariencia
            # Colores personalizados [color, tamaño de línea, nombre de referencia]
            self.line2, = self.ax2.plot([], [], 'orange', linewidth=2, label='ROI 2 (Naranja)')
            # Puntos especiales (puntos importantes en la evaluación) a mostrar en la gráfica [color, tamaño, marca, capa de dibujado, nombre de referencia]
            self.fmax_point2 = self.ax2.scatter([], [], c='red', s=100, zorder=5, label='Fmax') # Intensidad máxima alcanzada en ROI2
            self.tmax_point2 = self.ax2.scatter([], [], c='green', s=80, marker='^', zorder=5, label='_nolegend_') # Instante en el que se alcanza Fmax en ROI2
            self.t0_point2 = self.ax2.scatter([], [], c='purple', s=80, marker='v', zorder=5, label='t₀ (inyección)') # Instante (para ROI2) en el que se expande ICG (intensidad al 30%)
            self.fmin_point2 = self.ax2.scatter([], [], c='yellow', s=100, zorder=5, label='Fmin') # Intensidad mínima alcanzada (tras Fmax) en ROI2
            self.tmin_point2 = self.ax2.scatter([], [], c='green', s=80, marker='^', zorder=5, label='_nolegend_') # Instante en el que se alcanza Fmin (tras Tmax) en ROI2
            self.ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='_nolegend_') # Líneas que referencian el 50% de intensidad del ICG para cada región de interés
            # Leyendas (expresa los símbolos que representan cada punto útil/importante en la gráfica) [posición en la celda del grid, tamaño de leyenda]
            self.ax2.legend(loc='upper left', fontsize=8)
    
        #self.fig.tight_layout() # Ajusta automáticamente el layout de la figura, ideal para las actualizaciones que va a tener durante el tiempo
        #self.fig.show() # Muestra la figura creada
        #self.fig.canvas.draw() # Muestra el canvas de la figura creada
        #plt.pause(0.001) # Pausa la ejecución 0.001 segundos para dar tiempo a que se incialice todo
        
    def calculate_metrics(self, tiempos, valores, roi_id):
        
        """
        Calcula métricas de perfusión para una región de interés (ROI).

        Se analiza la curva de fluorescencia del ICG (Verde de Indocianina)
        para extraer parámetros hemodinámicos y de perfusión que permiten evaluar
        la función vascular y el flujo sanguíneo en el tejido de interés indicado
        por el usuario.

        Métricas calculadas:
            - Fmax: Intensidad máxima alcanzada (pico de fluorescencia)
            - Tmax: Instante en el que se alcanza Fmax (tiempo al pico)
            - t0: Inicio de inyección, definido como el momento en que la
                intensidad alcanza el 15% del valor máximo
            - Fmin: Intensidad mínima alcanzada (tras Fmax)
            - Tmin: Instante en el que se alcanza Fmin (tras Tmax)
            - Pendiente subida: Tasa de ascenso de la curva
            - Pendiente bajada: Tasa de descenso de la curva
            - Fase actual: Estado de la curva (ascenso, meseta, aclaramiento)

        Args:
            tiempos (list): Lista de tiempos de cada medición para una región
                de interés. Los valores deben estar en orden cronológico.
                Formato esperado: [t1, t2, t3, ...] en segundos.
            valores (list): Lista de intensidades (%) de ICG para la misma ROI.
                Los valores deben corresponder uno a uno con la lista de tiempos.
                Formato esperado: [v1, v2, v3, ...] en porcentaje (0-100).
            roi_id (int): Identificador de la región de interés (1 para ROI
                izquierdo, 2 para ROI derecho). Se utiliza para etiquetar
                las métricas en el diccionario de resultados.

        Returns:
            dict[str, list]: Diccionario con las métricas calculadas. La estructura
            es {'nombre_metrica': [valor_roi1, valor_roi2]} o similar según
            el formato de salida deseado.
        """
        
        if len(valores) < 3:
            return self.metrics1 if roi_id == 1 else self.metrics2

        metrics = self.metrics1 if roi_id == 1 else self.metrics2
        
        # Fmax (intensidad máxima) y Tmax (instante en alcanzar Fmax)
        fmax_idx = int(np.argmax(valores))
        fmax = valores[fmax_idx]
        tmax = tiempos[fmax_idx]

        metrics['fmax'] = fmax
        metrics['tmax'] = tmax
        metrics['fmax_point'] = (tmax, fmax)

        # T0 (primer punto > 15% de Fmax) [instante de inyección ICG]
        t0_idx = next((i for i, v in enumerate(valores) if v >= 0.15 * fmax), None)

        if t0_idx is not None:
            t0 = tiempos[t0_idx]
            v0 = valores[t0_idx]
            metrics['t0'] = t0
            metrics['t0_point'] = (t0, v0)
        else:
            metrics['t0'] = None
            metrics['t0_point'] = None

        # Pendiente de subida (T0 → Fmax)
        if t0_idx is not None and fmax_idx > t0_idx:
            dt = tiempos[fmax_idx] - tiempos[t0_idx]
            dv = valores[fmax_idx] - valores[t0_idx]
            metrics['slope_up'] = dv / dt if dt > 0 else 0
        else:
            metrics['slope_up'] = 0

        # Fmin (intensidad mínima) y Tmin (instante en alcanzar Fmin) tras alcanzar un máximo
        fmin = None
        tmin = None
        if fmax_idx < len(valores) - 1:
            # Lista de valores/tiempo después Fmax
            post_max_values = valores[fmax_idx + 1:]
            post_max_times = tiempos[fmax_idx + 1:]
            
            fmin_idx= int(np.argmin(post_max_values)) # Mínimo de esa lista
            fmin = post_max_values[fmin_idx]
            tmin = post_max_times[fmin_idx]
            
            metrics['fmin'] = fmin
            metrics['tmin'] = tmin
            metrics['fmin_point'] = (tmin, fmin)
        else: # Si no hay valores después del máximo, no se calcula Tmin
            metrics['fmin'] = None
            metrics['tmin'] = None
            metrics['fmin_point'] = None

        # Pendiente de bajada (Fmax → Fmin)
        if tmin is not None:
            dt = tmin - tmax
            dv = fmax - fmin
            metrics['slope_down'] = dv / dt if dt > 0 else 0
        else:
            metrics['slope_down'] = 0

        # Fase actual (últimos puntos sucedidos) con Regresión lineal
        window_size = min(5, len(valores))
        recent_times = tiempos[-window_size:]
        recent_vals = valores[-window_size:]

        if len(recent_times) >= 2:
            slope, _, _, _, _ = linregress(recent_times, recent_vals)
            slope_recent = slope
        else:
            slope_recent = 0.0

        asc = 0.08   # Pendiente positiva > 0.08 (ascenso)
        des = 0.08   # Pendiente negativa < -0.08 (descenso)
        mes = 0.04   # Pendiente entre -0.04 y 0.04 (meseta)

        if abs(slope_recent) <= mes:
            metrics['phase'] = 'meseta'
        elif slope_recent > asc:
            metrics['phase'] = 'ascenso'
        elif slope_recent < -des:
            metrics['phase'] = 'aclaramiento'
        else:
            metrics['phase'] = 'meseta'

        return metrics
    
    def update_metrics_panel(self):
        
        """
        Actualiza el panel lateral con las métricas de ambos ROIs.

        Se refresca la interfaz gráfica del panel lateral, mostrando
        los valores actuales de las métricas de perfusión calculadas 
        para cada región de interés (ROI izquierdo y ROI derecho).

        El panel lateral contiene información como:
        - Fmax: Intensidad máxima alcanzada
        - Tmax: Tiempo al pico de intensidad
        - t0: Tiempo de inicio de inyección
        - Fmin: Intensidad mínima alcanzada (tras Fmax)
        - Tmin: Instante en el que se alcanza Fmin (tras Tmax)
        - Pendiente subida: Tasa de ascenso
        - Pendiente bajada: Tasa de descenso
        - Fase actual: Estado de la curva (ascenso, meseta, aclaramiento)

        Returns:
            None: No retorna valor explícito. Actualiza el contenido del panel
            lateral en la interfaz gráfica.
        """
        
        self.metrics_ax.clear()
        self.metrics_ax.axis('off')
        
        # Panel lateral de métricas de ROI1
        text1 = "\n____ ROI 1 ____\n"
        if self.metrics1['fmax'] is not None:
            text1 += f"Fmax: {self.metrics1['fmax']:.1f}%\n"
            text1 += f"Tmax: {self.metrics1['tmax']:.1f}s\n"
        if self.metrics1['t0'] is not None:
            text1 += f"t₀: {self.metrics1['t0']:.1f}s\n"
        if self.metrics1['fmin'] is not None:
            text1 += f"Fmin: {self.metrics1['fmin']:.1f}%\n"
            text1 += f"Tmin: {self.metrics1['tmin']:.1f}s\n"
        if self.metrics1['slope_up'] is not None:
            text1 += f"Pendiente subida: {self.metrics1['slope_up']:.2f}%/s\n"
        if self.metrics1['slope_down'] is not None:
            text1 += f"Pendiente bajada: {self.metrics1['slope_down']:.2f}%/s\n"
        text1 += f"Fase: {self.metrics1['phase']}\n"
        
        # Mostrar en panel en la figura creada
        self.metrics_ax.text(0.1, 0.9, text1, transform=self.metrics_ax.transAxes,
                            fontsize=10, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5)) # Celda superior
        
        # Texto para ROI2
        text2 = "\n____ ROI 2 ____\n"
        if self.metrics2['fmax'] is not None:
            text2 += f"Fmax: {self.metrics2['fmax']:.1f}%\n"
            text2 += f"Tmax: {self.metrics2['tmax']:.1f}s\n"
        if self.metrics2['t0'] is not None:
            text2 += f"t₀: {self.metrics2['t0']:.1f}s\n"
        if self.metrics2['fmin'] is not None:
            text2 += f"Fmin: {self.metrics2['fmin']:.1f}%\n"
            text2 += f"Tmin: {self.metrics2['tmin']:.1f}s\n"
        if self.metrics2['slope_up'] is not None:
            text2 += f"Pendiente subida: {self.metrics2['slope_up']:.2f}%/s\n"
        if self.metrics2['slope_down'] is not None:
            text2 += f"Pendiente bajada: {self.metrics2['slope_down']:.2f}%/s\n"
        text2 += f"Fase: {self.metrics2['phase']}\n"
        
        # Mostrar en panel en la figura creada
        self.metrics_ax.text(0.1, 0.4, text2, transform=self.metrics_ax.transAxes,
                            fontsize=10, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='orange', alpha=0.5)) # Celda inferior
    
    def update_graph(self, roi_id, value, current_time):
        
        """
        Actualiza la gráfica correspondiente al ROI con nuevos datos de intensidad.

        Añade un nuevo punto a la curva tiempo-intensidad del ROI
        especificado, permitiendo la visualización dinámica de la 
        fluorescencia del ICG en tiempo real.

        Args:
            roi_id (int): Identificador de la región de interés.
                - 1: ROI izquierdo (azul)
                - 2: ROI derecho (naranja)
            value (float): Valor de intensidad de ICG a registrar.
                Generalmente expresado en porcentaje (0-100) o en valores
                normalizados de luminosidad.
            current_time (float): Tiempo actual en segundos.
        Returns:
            NDArray: Devuelve en forma de array de la figura gráfica con sus
            subplot (activos) actualizados
        """
        
        if roi_id == 1:
            if self.ax1 is None: # No hay gráfica para ROI1
                return
            
            self.tiempos1.append(current_time) # Añadir nuevo instante a la lista de tiempos de ROI1
            self.valores1.append(value) # Añadir nueva intensidad a la lista de intensidades de ROI1
            
            if self.line1 is not None:
                self.line1.set_data(self.tiempos1, self.valores1) # Actualizar línea de ROI1
            self.metrics1 = self.calculate_metrics(self.tiempos1, self.valores1, 1) or self.metrics1 # Calcular métricas objetivas de ROI1
                       
            # Actualizar puntos especiales (si existen)
            if self.metrics1['fmax_point']:
                self.fmax_point1.set_offsets([self.metrics1['fmax_point']]) # Fmax
            if self.metrics1['t0_point']:
                self.t0_point1.set_offsets([self.metrics1['t0_point']]) # T0
            if self.metrics1['fmin_point']:
                self.fmin_point1.set_offsets([self.metrics1['fmin_point']]) # Fmin
            
            # Ajustar límites
            if len(self.tiempos1) >= 2:
                self.ax1.set_xlim(min(self.tiempos1), max(self.tiempos1))
            elif len(self.tiempos1) == 1:
                self.ax1.set_xlim(self.tiempos1[0] - 0.5, self.tiempos1[0] + 0.5)
            self.ax1.relim() # Recalcular límites internos del eje X
            self.ax1.autoscale_view() # Ajustar automáticamente la vista del eje X (zoom dinámico)
                
        elif roi_id == 2:
            if self.ax2 is None: # No hay gráfica para ROI2
                return 
            
            self.tiempos2.append(current_time) # Añadir nuevo instante a la lista de tiempos de ROI2
            self.valores2.append(value) # Añadir nueva intensidad a la lista de intensidades de ROI2
            
            if self.line2 is not None:
                self.line2.set_data(self.tiempos2, self.valores2) # Actualizar línea de ROI2
            self.metrics2 = self.calculate_metrics(self.tiempos2, self.valores2, 2) or self.metrics2 # Calcular métricas objetivas de ROI2
            
            # Actualizar puntos especiales (si existen)
            if self.metrics2['fmax_point']:
                self.fmax_point2.set_offsets([self.metrics2['fmax_point']]) # Fmax
            if self.metrics2['t0_point']:
                self.t0_point2.set_offsets([self.metrics2['t0_point']]) # T0
            if self.metrics2['fmin_point']:
                self.fmin_point2.set_offsets([self.metrics2['fmin_point']]) # Fmin
            
            # Ajustar límites
            if len(self.tiempos2) >= 2:
                self.ax2.set_xlim(min(self.tiempos2), max(self.tiempos2))
            elif len(self.tiempos2) == 1:
                self.ax2.set_xlim(self.tiempos2[0] - 0.5, self.tiempos2[0] + 0.5)
            self.ax2.relim() # Recalcular límites internos del eje X
            self.ax2.autoscale_view() # Ajustar automáticamente la vista del eje X (zoom dinámico)
        
        if self.ax1 is not None or self.ax2 is not None:
            self.update_metrics_panel() # Actualizar panel de métricas
            self.fig.canvas.draw() # Muestra el canvas de la figura creada
            # Convertir la figura a un array numpy
            buf = self.fig.canvas.buffer_rgba()
            return np.asarray(buf)
        else:
            return None
        
    def exist_graph(self, roi_id):
        
        """
        Evalúa si la gráfica de la región de interés dada existe (está instanciada) en el instante actual.

        Criterio de evaluación:
        - GRÁFICA EXISTENTE: Su subplot está instanciado.
        - GRÁFICA NO EXISTENTE: Su subplot está NO instanciado.
        
        Args:    
            roi_id (int): Identificador de la región de interés.
                - 1: ROI izquierdo (azul)
                - 2: ROI derecho (naranja)

        Returns:
            bool: True para cuando exista la gráfica, False en caso contrario.
        """
        if self.fig is None:
            return False
        if roi_id == 1:
            return self.ax1 is not None
        else:
            return self.ax2 is not None
        
    def destroy_graph(self, roi_id):
        
        """
        Destructor real de la ventana (la figura) de gráficas.

        Se encarga de liberar los recursos asociados a la evaluación 
        tiempo-intensidad una vez que ha finalizado su procesamiento. 
        
        Args:
            roi_id (int): Identificador de la región de interés.
            - 1: ROI izquierdo (azul)
            - 2: ROI derecho (naranja)
        
        Returns:
            None: Pone a None todos los parámetros empleados para la representación
            gráfica de las métricas de evaluación de las regiones de interés. 
        """
        
        if self.fig is None:
            # Limpiar referencias colgantes aunque no haya figura
            if roi_id == 1:
                self.ax1 = None
                self.line1 = None
                self.tiempos1 = []
                self.valores1 = []
                self.metrics1 = self.reset_metrics()
            else:   
                self.ax2 = None
                self.line2 = None
                self.tiempos2 = []
                self.valores2 = []
                self.metrics2 = self.reset_metrics()
            return

        if roi_id == 1 and self.ax1 is not None:
            # Limpiar y eliminar el subplot de ROI1
            self.ax1.clear()
            self.fig.delaxes(self.ax1)
            self.ax1 = None
            self.line1 = None
            self.fmax_point1 = None
            self.tmax_point1 = None
            self.t0_point1 = None
            self.fmin_point1 = None
            self.tmin_point1 = None
            self.tiempos1 = []
            self.valores1 = []
            self.metrics1 = self.reset_metrics()
            
        elif roi_id == 2 and self.ax2 is not None:
            # Limpiar y eliminar el subplot de ROI2
            self.ax2.clear()
            self.fig.delaxes(self.ax2)
            self.ax2 = None
            self.line2 = None
            self.fmax_point2 = None
            self.tmax_point2 = None
            self.t0_point2 = None
            self.fmin_point2 = None
            self.tmin_point2 = None
            self.tiempos2 = []
            self.valores2 = []
            self.metrics2 = self.reset_metrics()
        
        if self.ax1 is None and self.ax2 is None and self.fig is not None:
            plt.close(self.fig) # Si no quedan gráficas, cerrar la figura
            self.fig = None
            self.metrics_ax = None
        else:
            # Reajustar layout después de eliminar
            try:
                self.fig.tight_layout()
                self.fig.canvas.draw()
            except Exception:
                pass