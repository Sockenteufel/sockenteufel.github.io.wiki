# La regresión lineal explicada en 5 minutos

_Podría decirse que el modelo de aprendizaje de la máquina más fundamental explicado de la forma más sencilla posible._

![](https://miro.medium.com/max/1280/1*hLWUW_4ZPjKyP01Bnlyv4w.png)

La regresión lineal es uno de los enfoques más utilizados para modelar la relación entre dos o más variables. Se puede aplicar en cualquier lugar, desde la previsión de ventas para la planificación de inventarios para determinar el impacto de los gases de efecto invernadero en las temperaturas mundiales hasta la predicción del rendimiento de los cultivos en función de las precipitaciones.

En este post, repasaremos lo que es la regresión lineal, cómo funciona, y crearemos un modelo de aprendizaje automático para predecir la esperanza de vida media de una persona en base a una serie de factores.

## ¿Qué es la Regresión Lineal?

Según Wikipedia, la regresión lineal es un enfoque lineal para modelar la relación entre una variable dependiente y una o más variables independientes. En términos más simples, es la "línea de mejor ajuste" que representa un conjunto de datos.

A continuación se muestra un ejemplo de una línea que se ajusta mejor a los puntos de datos. Al crear una línea de mejor ajuste, se puede predecir dónde pueden estar los puntos futuros e identificar los valores atípicos. Por ejemplo, supongamos que este gráfico representa el precio de los diamantes basado en el peso. Si miramos el punto rojo, podemos ver que este diamante en particular está sobrevalorado porque cuesta mucho más dado el mismo peso que otros diamantes. De forma similar, el punto verde está infravalorado porque cuesta mucho menos que otros diamantes con pesos similares.  
![](https://miro.medium.com/max/1292/0*gn442lqr87D676T7.png)

Entonces, ¿cómo encuentras la línea de mejor ajuste? Averigüémoslo.

## Cómo funciona la Regresión Lineal Simple

![](https://miro.medium.com/max/1138/0*8Y4Lgp2Hw9_zjZJF.png)

Vamos a centrarnos en la **regresión lineal simple**. La línea de mejor ajuste, o la ecuación que representa los datos, se encuentra minimizando la distancia cuadrada entre los puntos y la línea de mejor ajuste, también llamada **error al cuadrado**.

Para dar un ejemplo, hay dos "línea de mejor ajuste" que se muestran arriba, la línea roja y la línea verde. Observa cómo el error (las líneas verdes entre la línea de mejor ajuste y los puntos) es mucho mayor que la línea roja. El objetivo de la regresión es encontrar una ecuación en la que la suma de los errores se minimice.

Si quieres saber las matemáticas que hay detrás, puedes ver los videos de la Academia Khan [aqui](https://www.khanacademy.org/math/statistics-probability/describing-relationships-quantitative-data/more-on-regression/v/squared-error-of-regression-line), donde encuentran las derivadas parciales de m y b.

Si quieres usar la regresión lineal simple, puedes usar la clase de Regresión Lineal de la biblioteca de scikit-learn.
~~~
from sklearn.linear_model import LinearRegression
~~~
## Regresión Lineal Múltiple

La regresión lineal simple es útil cuando se quiere encontrar una ecuación que represente dos variables, la variable independiente (x) y la variable dependiente (y). ¿Pero qué pasa si tienes muchas variables independientes? Por ejemplo, el precio de un coche probablemente se basa en múltiples factores, como su potencia, el tamaño del coche y el valor de la propia marca.

Aquí es cuando entra en juego la regresión múltiple. La **regresión múltiple** se usa para explicar la relación entre una variable dependiente y más de una variable independiente.

La imagen de abajo muestra una gráfica entre los ingresos (y) y la antigüedad y los años de educación (x). Cuando hay dos variables independientes, se encuentra un **plano de mejor ajuste** en lugar de una línea de mejor ajuste.

![](https://miro.medium.com/max/623/0*psD7qYAMMksv2Ufm.png)

## Regresión polinómica

¿Qué pasaría si tuvieras un conjunto de datos donde su línea de mejor ajuste no es lineal (como la imagen de abajo). Aquí es cuando querrías usar la regresión polinómica. Usando Wikipedia de nuevo, se define como una forma de análisis de regresión en la que la relación entre la variable independiente x y la variable dependiente y se modela como un polinomio de enésima potencia en x. En términos más sencillos, se ajusta a una relación no lineal entre x e y.

![](https://miro.medium.com/max/408/0*TA0IULwz9DYyq2MH.png)

Cuando se quiere usar la regresión polinómica, se necesitan unas pocas líneas de código adicionales:
~~~
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = n) #where n is equal to the number of degrees that you want
~~~

## Ejemplo: Predicción de la esperanza de vida media

Para demostrar cómo construir un modelo de regresión en Python, utilicé el conjunto de datos de la 'Expectativa de Vida (OMS) en Kaggle [aqui](https://www.kaggle.com/kumarajarshi/life-expectancy-who). Mi objetivo era crear un modelo que pudiera predecir la expectativa de vida media de una persona en un país determinado en un año determinado basado en una serie de variables. Tengan en cuenta que este es un modelo muy básico - mi próximo post pasará por diferentes métodos para mejorar un modelo de regresión.

En cuanto a la preparación de los datos, más o menos seguí los pasos que expuse en mis entradas del blog de la AED.

[Parte 1 (Aqui)](https://medium.com/swlh/exploratory-data-analysis-what-is-it-and-why-is-it-so-important-part-1-2-240d58a89695)  
[Parte 2 (Aqui)](https://medium.com/@terenceshin/exploratory-data-analysis-visualizing-variables-part-2-2-ec172d16c61e)

Hay un par de temas nuevos que introduje en este modelo, como la conversión de datos categóricos (países) en variables ficticias y la evaluación del factor de inflación de la varianza (VIF) de todas las variables. Una vez más, voy a repasar todos estos nuevos temas en mi próxima entrada de blog.

![](https://miro.medium.com/max/956/0*LRio-AJBSZK0dIdj.png)

Una cosa que quería compartir era el mapa de calor de correlación porque hay algunas correlaciones realmente interesantes aquí:

* Hay una fuerte correlación positiva entre la "Escolaridad" y la "Esperanza de Vida" de 0,73. Esto puede deberse a que la educación está más establecida y prevalece en los países más ricos. Esto significa que los países con menos corrupción, infraestructura, asistencia sanitaria, bienestar, etc.
* De manera similar al punto anterior, hay una correlación positiva moderada entre el "PIB" y la "Esperanza de Vida" de 0,44, muy probablemente debido a la misma razón.
* Sorprendentemente, hay una correlación positiva moderada entre el "Alcohol" y la "Esperanza de Vida" de 0,40. Supongo que esto se debe al hecho de que sólo los países más ricos pueden permitirse el alcohol o el consumo de alcohol es más frecuente entre las poblaciones más ricas.
~~~
# Create Model
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeaturespoly_reg = PolynomialFeatures(degree = 2)
X_poly = poly_reg.fit_transform(X)
poly_reg.fit(X_poly, y)X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=.30, random_state=0)
regressor = LinearRegression()
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)
~~~
Después de limpiar los datos, ejecuté el código anterior para crear mi modelo de regresión múltiple polinómica con un MAE de 8,22 y un rango de 44,4. En mi próxima entrada en el blog, presentaré varios métodos para mejorar un modelo de regresión (también aplicable a la mayoría de los modelos de aprendizaje automático) usando el mismo conjunto de datos que usé aquí.


***
Escrito por: Terence Shin  
[Original Aqui](https://towardsdatascience.com/linear-regression-explained-in-5-minutes-5d643ca0a662)
