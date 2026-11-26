# 1. INFORMACJE O ZESPOLE I WSPÓŁPRACOWNIKACH

'''
Zespół: Adam Babacki, Celina Dabacka.
Model: jest wyłącznie dziełem Zespołu. 
Implementacja: przy pomocy Gemini Thinking 3.6 (wczytywanie danych i używanie ramek Pandas). Reszta jest dziełem Zespołu.
'''

# 2. IMPORT UŻYWANYCH MODUŁÓW/BIBLIOTEK
#    UWAGA: lista dopuszczalnych modułów/bibliotek jest mocno ograniczona!

import numpy as np
import pandas as pd

# 3. DEFINICJA FUNKCJI IMPLEMENTUJĄCEJ MODEL

def flu_predict(year: int, region: str, infected: str, vaccinated: str, weather: str) -> list[float]: # specyfikacja typów danych i wyników
    df_infected_data = pd.read_csv(infected)
    df_vaccinated_data = pd.read_csv(vaccinated)
    df_weather_data = pd.read_csv(weather)
    
    # To bardzo kiepski model ;-)
    my_lazy_forecast = np.repeat(1.0, 5)
    
    forecast = my_lazy_forecast.tolist() # funkcja musi zwracać "zwykłą" listę Pythona
    
    return forecast
