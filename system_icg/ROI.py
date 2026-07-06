class ROI:
    def __init__(self):
        
        """
        Constructor de la clase ROI (Region of Interest).

        Inicializa una nueva instancia de región de interés, estableciendo los
        las proporciones predeterminadas del objeto dentro de una ventana

        El comportamiento esperado es:
        - Al construir: Se instancian las proporciones dibujadas por el usuario del ROI
        - Al destruir: Se limpian y liberan las proporciones almacenadas

        Returns:
            None: No retorna valor explícito. Inicializa internamente
            los atributos del objeto ROI para su procesamiento posterior.
        """
        
        self.x = 0
        self.y = 0
        self.w = 0
        self.h = 0
        self.bbox_init = (0,0,0,0)
        
    def construirROI(self, shape: list):
        
        """
        Constructor real de la región de interés dibujada por el usuario.

        Inicializa una instancia concreta de ROI basada en las
        coordenadas y dimensiones proporcionadas por el usuario a través de
        la interacción con la interfaz gráfica (eventos del mouse).

        Args:
            shape (list): Lista con los datos necesarios para instanciar la ROI.
                Debe contener las proporciones geométricas en formato [x, y, w, h],
                donde:
                - x, y: Coordenadas de la esquina superior izquierda
                - w, h: Ancho y alto de la región en píxeles

        Returns:
            None: No retorna valor explícito. Instancia las proporciones dibujadas (las iniciales)
            de esta región de interés, situada dentro de la ventana mostrada
        """
        
        self.x = shape[0] # Coordenada X
        self.y = shape[1] # Coordenada Y
        self.w = shape[2] # Ancho
        self.h = shape[3] # Alto
        self.bbox_init = tuple(shape) # Proporciones iniciales (de referencia) del ROI
        
    def getX(self):
        
        """
        Getter de la coordenada X del origen de la región de interés.

        Retorna la coordenada horizontal (X) de la esquina superior izquierda
        de la región de interés actualmente dibujada.

        Returns:
            int: Coordenada X del origen del ROI en píxeles.
        """
        
        return self.x
    
    def getY(self):
        
        """
        Getter de la coordenada Y del origen de la región de interés.

        Retorna la coordenada vertical (Y) de la esquina superior izquierda
        de la región de interés actualmente dibujada.

        Returns:
            int: Coordenada Y del origen del ROI en píxeles.
        """
        
        return self.y
    
    def getW(self):
        
        """
        Getter del ancho de la región de interés.

        Retorna la dimensión horizontal (ancho) de la región de interés
        actualmente dibujada por el usuario.

        Returns:
            int: Ancho del ROI en píxeles.
        """
        
        return self.w
    
    def getH(self):
        
        """
        Getter del alto de la región de interés.

        Retorna la dimensión vertical (alto) de la región de interés
        actualmente dibujada por el usuario.

        Returns:
            int: Alto del ROI en píxeles.
        """
        
        return self.h
    
    def getShape(self):
        
        """
        Getter de todas las proporciones actuales (modificadas posiblemente por controladores)
        de la región de interés.

        Retorna las coordenadas y dimensiones actuales que definen la
        región de interés representadas en la ventana.

        Returns:
            list: Lista con las proporciones actuales del ROI en formato [x, y, w, h],
            donde:
                - x, y: Coordenadas de la esquina superior izquierda en píxeles
                - w, h: Ancho y alto del ROI en píxeles
        """
        
        return [self.x, self.y, self.w, self.h]
    
    def getBboxInit(self):
        
        """
        Getter de todas las proporciones iniciales (limpias) de la región de interés.

        Retorna las coordenadas y dimensiones completas que definen la
        región de interés dibujadas por el usuario.

        Returns:
            list: Lista con las proporciones actuales del ROI en formato [x, y, w, h],
            donde:
                - x, y: Coordenadas de la esquina superior izquierda en píxeles
                - w, h: Ancho y alto del ROI en píxeles
        """
        
        return self.bbox_init
    
    def setSize(self, w, h):
        
        """
        Setter del tamaño de la región de interés.

        Establece las  dimensiones que definen el ROI. Este método es utilizado principalmente
        cuando el trackeo está activado, permitiendo reestablecer ajustar los datos geométricos
        del ROI después de haber sido dibujado inicialmente por el usuario.

        Args:
            w (int): Ancho del ROI en píxeles
            h (int): Alto del ROI en píxeles
        """
        
        self.w = w
        self.h = h 
    
    def setShape(self, x, y, w, h):
        
        """
        Setter de todas las proporciones de la región de interés.

        Establece las coordenadas y dimensiones que definen el ROI. Este método
        es utilizado principalmente cuando el trackeo está activado, permitiendo
        reestablecer los datos geométricos del ROI después de haber sido dibujado
        inicialmente por el usuario.

        Args:
            x (int): Coordenada X de la esquina superior izquierda del ROI en píxeles
            y (int): Coordenada Y de la esquina superior izquierda del ROI en píxeles
            w (int): Ancho del ROI en píxeles
            h (int): Alto del ROI en píxeles
        """
        
        self.x = x
        self.y = y
        self.w = w
        self.h = h
               
    def Existe(self):
        
        """
        Evalúa si la región de interés existe (está instanciada) en el instante actual.

        Verifica si el ROI posee proporciones geométricas válidas, lo que indica
        que ha sido correctamente construido y está disponible para su procesamiento.

        Criterio de evaluación:
        - ROI EXISTENTE: Todas las proporciones (x, y, w, h) son distintas de cero
        - ROI NO EXISTENTE: Al menos una de las proporciones es cero

        Returns:
            bool: True si todas las proporciones del ROI están instanciadas
            (valores mayores a uno), False en caso contrario.
        """
        
        if (self.w > 1 and self.h > 1):
            return True
        else:
            return False
        
    def estaDentro(self, xp, yp):
        
        """
        Evalúa si un punto se encuentra dentro de la región de interés existente.

        Determina si las coordenadas proporcionadas pertenecen al área definida
        por el ROI actual. Dicho punto se considera dentro de la región si cumple
        con las siguientes condiciones:
        - xp está entre x y x + w (inclusive)
        - yp está entre y y y + h (inclusive)

        Args:
            xp (int): Coordenada X del punto seleccionado en la ventana en píxeles
            yp (int): Coordenada Y del punto seleccionado en la ventana en píxeles

        Returns:
            bool: True si el punto se encuentra DENTRO de la región de interés,
            False en caso contrario NO DENTRO.
        """
        
        if self.Existe():
            return (self.x <= xp < self.x + self.w) and (self.y <= yp < self.y + self.h)
        else:
            return False
        
    def eliminarROI(self):
        
        """
        Destructor de la región de interés existente.

        Se encarga de liberar los recursos asociados al ROI actual
        una vez que ha finalizado su procesamiento. Limpia las proporciones
        geométricas y restablece el objeto a su estado inicial.

        Returns:
            None: No retorna valor explícito. Pone a cero las proporciones (x, y, w, h)
            del ROI actual, liberando así los recursos asociados tras finalizar su procesamiento.
        """
        
        self.x = 0
        self.y = 0
        self.w = 0
        self.h = 0
        self.bbox_init = (0,0,0,0)
        
            