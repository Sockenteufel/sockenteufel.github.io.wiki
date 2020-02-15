# ¿Qué es el análisis exploratorio de datos?

El Análisis Exploratorio de Datos (ADE), también conocido como Exploración de Datos, es un paso del Proceso de Análisis de Datos, en el que se utilizan varias técnicas para comprender mejor el conjunto de datos que se está utilizando.

"Entender el conjunto de datos" puede referirse a un número de cosas que incluyen, pero no se limitan a...

* Extrayendo variables importantes y dejando atrás variables inútiles
* Identificar los valores atípicos, los valores perdidos o el error humano
* Comprender la relación o la falta de ella entre las variables
* En última instancia, maximizar la comprensión de un conjunto de datos y minimizar el posible error que puede ocurrir más tarde en el proceso

## Esto es por lo que es importante.

¿Has oído hablar de la frase "basura que entra, basura que sale"?

Con EDA, es más como, "basura dentro, realizar EDA, posiblemente basura fuera".

Al realizar la EDA, se puede convertir un conjunto de datos casi utilizables en un conjunto de datos completamente utilizables. No estoy diciendo que la EDA pueda mágicamente hacer que cualquier conjunto de datos esté limpio, eso no es cierto. Sin embargo, muchas técnicas de EDA pueden remediar algunos problemas comunes que están presentes en todos los conjuntos de datos.

***
_El análisis exploratorio de datos hace dos cosas principales:_

_1. Ayuda a limpiar un conjunto de datos._

_2. Te da una mejor comprensión de las variables y las relaciones entre ellas._
***
## Componentes de la AED

Para mí, hay componentes principales de la exploración de datos:

1. Comprender sus variables
2. Limpiar el conjunto de datos
3. Analizar las relaciones entre las variables

En este artículo, echaremos un vistazo a los dos primeros componentes.

### 1. Entender sus variables

No sabes lo que no sabes. Y si no sabes lo que no sabes, ¿cómo se supone que vas a saber si tus ideas tienen sentido o no? No lo sabrás.

Para dar un ejemplo, estaba explorando los datos proporcionados por la NFL (datos aquí) para ver si podía descubrir algún conocimiento sobre las variables que aumentan la probabilidad de lesiones. Una de las ideas que obtuve fue que los Linebackers acumularon más de ocho veces más lesiones que los Tight Ends. Sin embargo, no tenía idea de cuál era la diferencia entre un Linebacker y un Tight End, y debido a esto, no sabía si mis ideas tenían sentido o no. Claro, puedo buscar en Google las diferencias entre los dos, pero no siempre podré confiar en Google! Ahora puedes ver por qué es tan importante entender tus datos. Veamos cómo podemos hacer esto en la práctica.

Como ejemplo, usé el mismo conjunto de datos que usé para crear mi primer modelo de Bosque al azar, el conjunto de datos de autos usados aquí. Primero, importé todas las bibliotecas que sabía que necesitaría para mi análisis y realicé algunos análisis preliminares.
~~~
Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import seaborn as sns#Understanding my variables
df.shape
df.head()
df.columns
~~~
**.shape** devuelve el número de filas por el número de columnas de mi conjunto de datos. Mi resultado fue (525839, 22), lo que significa que el conjunto de datos tiene 525839 filas y 22 columnas.

**.head()** devuelve las primeras 5 filas de mi conjunto de datos. Esto es útil si quieres ver algunos valores de ejemplo para cada variable.

**.columns** devuelve el nombre de todas las columnas del conjunto de datos.

![](https://miro.medium.com/max/2000/0*Tn2_whj1n4JCNhYa.png)

Una vez que conocí todas las variables del conjunto de datos, quise entender mejor los diferentes valores de cada variable.
~~~
df.nunique(axis=0)
df.describe().apply(lambda s: s.apply(lambda x: format(x, 'f')))
~~~
**.nunique(axis=0)** devuelve el número de valores únicos para cada variable.

**.describe()** resume el recuento, la media, la desviación estándar, el mínimo y el máximo de las variables numéricas. El código que sigue a esto simplemente formatea cada fila al formato regular y suprime la notación científica ([Ver Aqui](https://stackoverflow.com/questions/40347689/dataframe-describe-suppress-scientific-notation/47207283))

![](https://miro.medium.com/max/2000/0*1awJ-8Bx7j9kgBHD.png)
![](https://miro.medium.com/max/1426/0*5RVjX15Q4sEANAyx.png)

Inmediatamente, noté un problema con el precio, el año y el odómetro. Por ejemplo, el precio mínimo y máximo son $0.00 y $3,048,344,231.00 respectivamente. Verá cómo me ocupé de esto en la siguiente sección. Todavía quería entender mejor mis variables discretas.
~~~
df.condition.unique()
~~~
Usando **.unique()**, eché un vistazo a mis variables discretas, incluyendo 'condición'.

![](https://miro.medium.com/max/2000/0*E17BqJoNF_J4I5nh.png)

Puedes ver que hay muchos sinónimos de cada uno, como "excelente" y "como nuevo". Aunque este no es el mejor ejemplo, habrá algunos casos en los que es ideal agrupar diferentes palabras. Por ejemplo, si estuvieras analizando los patrones climáticos, podrías querer reclasificar "nuboso", "gris", "nuboso con posibilidad de lluvia", y "mayormente nuboso" simplemente como "nuboso".

Más tarde verás que termino omitiendo esta columna debido a que tengo demasiados valores nulos, pero si quisieras reclasificar los valores de condición, podrías usar el código de abajo:
~~~
# Reclassify condition column  
def clean_condition(row):  
   good = ['good','fair']  
   excellent = ['excellent','like new']
   if row.condition in good:
        return 'good'   
   if row.condition in excellent:
        return 'excellent'    
    return row.condition# Clean dataframe  
def clean_df(playlist):  
    df_cleaned = df.copy()  
    df_cleaned['condition'] = df_cleaned.apply(lambda row: clean_condition(row), axis=1)  
    return df_cleaned# Get df with reclassfied 'condition' column  
df_cleaned = clean_df(df)print(df_cleaned.condition.unique())  
~~~
Y puedes ver que los valores han sido reclasificados abajo.
![](https://miro.medium.com/max/2000/0*UIUzEE5aaGOxiVlN.png)

## 2. Limpiando su conjunto de datos

Ahora sabes cómo reclasificar datos discretos si es necesario, pero hay una serie de cosas que todavía hay que mirar.

### a. Eliminar las variables redundantes

Primero me deshice de las variables que creía que eran redundantes. Esto incluye url, image_url y city_url.
~~~
df_cleaned = 
df_cleaned.copy().drop(['url','image_url','city_url'], axis=1)
~~~
### b. Selección de variables
Luego, quería deshacerme de las columnas que tuvieran demasiados valores nulos. Gracias a mi amigo, Richie, usé el siguiente código para eliminar cualquier columna que tuviera el 40% o más de sus datos como valores nulos. Dependiendo de la situación, podría querer aumentar o disminuir el umbral. Las columnas restantes se muestran a continuación.
~~~
NA_val = df_cleaned.isna().sum()def na_filter(na, threshold = .4): #only select variables that passees the threshold
    col_pass = []
    for i in na.keys():
        if na[i]/df_cleaned.shape[0]<threshold:
            col_pass.append(i)
    return col_passdf_cleaned = df_cleaned[na_filter(NA_val)]
df_cleaned.columns
~~~
![](https://miro.medium.com/max/2000/0*4r2Xsu_D2SBxET6F.png)
### c. Eliminación de valores atípicos

Revisando el tema tratado anteriormente, establecí parámetros para el precio, el año y el odómetro para eliminar cualquier valor fuera de los límites establecidos. En este caso, usé mi intuición para determinar los parámetros - estoy seguro de que hay métodos para determinar los límites óptimos, ¡pero aún no lo he investigado!
~~~
df_cleaned = df_cleaned[df_cleaned['price'].between(999.99, 99999.00)]
df_cleaned = df_cleaned[df_cleaned['year'] > 1990]
df_cleaned = df_cleaned[df_cleaned['odometer'] < 899999.00]df_cleaned.describe().apply(lambda s: s.apply(lambda x: format(x, 'f')))
~~~
Puedes ver que los valores mínimos y máximos han cambiado en los resultados de abajo.
![](https://miro.medium.com/max/1321/0*AWUDp-NtrXyz7xxw.png)
### d. Eliminación de filas con valores nulos

Por último, usé **.dropna(axis=0)** para eliminar las filas con valores nulos. Después del código de abajo, pasé de 371982 a 208765 filas.
~~~
df_cleaned = df_cleaned.dropna(axis=0)
df_cleaned.shape
~~~
## 3. Analizando las relaciones entre las variables
### Matriz de correlación

Lo primero que me gusta hacer cuando analizo mis variables es visualizarlas a través de una matriz de correlación porque es la forma más rápida de desarrollar una comprensión general de **todas** mis variables. Para revisar, la **correlación** es una medida que describe la relación entre dos variables - si quieres aprender más sobre ello, puedes revisar mi hoja de estadísticas aquí). Así, una **matriz de correlación** es una tabla que muestra los coeficientes de correlación entre muchas variables. Usé **sns.heatmap()** para trazar una matriz de correlación de todas las variables del conjunto de datos del coche usado.
~~~
# calculate correlation matrix
corr = df_cleaned.corr()# plot the heatmap
sns.heatmap(corr, xticklabels=corr.columns, yticklabels=corr.columns, annot=True, cmap=sns.diverging_palette(220, 20, as_cmap=True))
~~~
![](https://miro.medium.com/max/1011/0*zSbFQ2v2rkwvTbeX.png)
Podemos ver que hay una correlación positiva entre el precio y el año y una correlación negativa entre el precio y el odómetro. Esto tiene sentido ya que los coches nuevos son generalmente más caros, y los coches con más kilometraje son relativamente más baratos. También podemos ver que hay una correlación negativa entre el año y el odómetro, cuanto más nuevo es un coche, menos kilómetros recorre.

## Gráfica de dispersión

Es bastante difícil superar los mapas de calor de correlación cuando se trata de visualizaciones de datos, pero los diagramas de dispersión son posiblemente una de las visualizaciones más útiles cuando se trata de datos.

Un gráfico de dispersión es un tipo de gráfico que 'traza' los valores de dos variables a lo largo de dos ejes, como la edad y la altura. Los gráficos de dispersión son útiles por muchas razones: al igual que las matrices de correlación, permiten comprender rápidamente una relación entre dos variables, son útiles para identificar los valores atípicos, y son instrumentales cuando se trata de modelos de regresión múltiple polinómica (a los que nos referiremos en el próximo artículo). Utilicé **.plot()** y establecí el 'tipo' de **gráfico como dispersión**. También establecí el eje x como "odómetro" y el eje y como "precio", ya que queremos ver cómo los diferentes niveles de kilometraje afectan al precio.
~~~
df_cleaned.plot(kind='scatter', x='odometer', y='price')
~~~
![](https://miro.medium.com/max/455/0*ceAsLxPhH2P81PGq.png)  
Esto narra la misma historia que una matriz de correlación: hay una correlación negativa entre el odómetro y el precio. Lo bueno de los diagramas de dispersión es que comunican más información que eso. Otra idea que se puede asumir es que el kilometraje tiene un efecto decreciente en el precio. En otras palabras, la cantidad de kilometraje que un coche acumula al principio de su vida afecta al precio mucho más que más tarde, cuando el coche es más viejo. Puedes ver esto como los gráficos muestran una caída abrupta al principio, pero se vuelve menos abrupta a medida que se añade más kilometraje. Por eso la gente dice que no es una buena inversión comprar un coche nuevo.
~~~
df_cleaned.plot(kind='scatter', x='year', y='price')
~~~
![](https://miro.medium.com/max/472/0*u_lJvgiVI35ZAu9F.png)

Para dar otro ejemplo, el gráfico de dispersión anterior muestra la relación entre el año y el precio: cuanto más nuevo es el coche, más caro es probable que sea.

Como bonus, **sns.pairplot()** es una gran manera de crear scatterplots entre todas tus variables.
~~~
sns.pairplot(df_cleaned)
~~~
![](https://miro.medium.com/max/789/0*aSHJSJHj_r_ZFpKU.png)

### Histograma

Las matrices de correlación y los diagramas de dispersión son útiles para explorar la relación entre dos variables. Pero, ¿qué pasaría si sólo quisieras explorar una única variable por sí misma? Aquí es donde entran en juego los histogramas. Los histogramas parecen gráficos de barras pero muestran la distribución del conjunto de valores de una variable.
~~~
df_cleaned['odometer'].plot(kind='hist', bins=50, figsize=(12,6), facecolor='grey',edgecolor='black')df_cleaned['year'].plot(kind='hist', bins=20, figsize=(12,6), facecolor='grey',edgecolor='black')
~~~
![](https://miro.medium.com/max/750/0*A5YjXfSIecus5gKk.png)
~~~
df_cleaned['year'].plot(kind='hist', bins=20, figsize=(12,6), facecolor='grey',edgecolor='black')
~~~
![](https://miro.medium.com/max/763/0*Arc3waodFKrVU5lI.png)  
Podemos notar rápidamente que el automóvil promedio tiene un odómetro de 0 a poco más de 200.000 km y un año de alrededor de 2000 a 2020. La diferencia entre los dos gráficos es que la distribución del "odómetro" está positivamente sesgada mientras que la distribución del "año" está negativamente sesgada. El sesgo es importante, especialmente en áreas como las finanzas, porque muchos modelos asumen que todas las variables están normalmente distribuidas, lo que típicamente no es el caso.  
### Boxplot

Otra forma de visualizar la distribución de una variable es un diagrama de caja. Vamos a ver el "precio" esta vez como un ejemplo.
~~~
df_cleaned.boxplot('price')
~~~
![](https://miro.medium.com/max/476/0*J1JRnnTlE5qWVP7p.png)  
Los boxplots no son tan intuitivos como los otros gráficos mostrados arriba, pero comunica mucha información a su manera. La imagen de abajo explica cómo leer una gráfica de caja. Inmediatamente se puede ver que hay un número de valores atípicos para el precio en el rango superior y que la mayoría de los precios caen entre 0 y 40.000 dólares.

![](https://miro.medium.com/max/198/0*GWZmD1Z7JuZDHlvC.png)

Hay varios otros tipos de visualizaciones que no fueron cubiertos y que puedes usar dependiendo del conjunto de datos como gráficos de barras apilados, gráficos de área, gráficos de violín, e incluso visualizaciones geoespaciales.

Al realizar los tres pasos del análisis exploratorio de datos, tendrá una comprensión mucho mejor de sus datos, lo que facilitará la elección de su modelo, sus atributos y el refinamiento general de los mismos.

Written by
Terence Shin
[Texto Original](https://towardsdatascience.com/an-extensive-guide-to-exploratory-data-analysis-ddd99a03199e)


