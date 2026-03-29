
import os
import sqlite3
import joblib
import pandas as pd
import matplotlib.pyplot as plt

DB_NAME = "finance.db"
MODEL_FILE = "risk_model.pkl"
CSV_FILE = "harcama.csv"


def veriyi_yukle(csv_file: str) -> pd.DataFrame:
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"{csv_file} bulunamadı.")

    data = pd.read_csv(csv_file)
    gerekli_sutunlar = ["gelir", "gider", "tasarruf", "borc", "risk"]

    eksik = [sutun for sutun in gerekli_sutunlar if sutun not in data.columns]
    if eksik:
        raise ValueError(f"CSV içinde eksik sütunlar var: {eksik}")

    return data


def sqlite_kaydet(data: pd.DataFrame, db_name: str = DB_NAME):
    conn = sqlite3.connect(db_name)
    data.to_sql("finans_veri", conn, if_exists="replace", index=False)
    conn.close()


def risk_skoru_hesapla(row: pd.Series) -> float:
    gelir = row["gelir"]
    gider = row["gider"]
    tasarruf = row["tasarruf"]
    borc = row["borc"]

    if gelir <= 0:
        return 100.0

    harcama_orani = gider / gelir
    borc_orani = borc / gelir
    tasarruf_orani = tasarruf / gelir

    skor = (harcama_orani * 45) + (borc_orani * 40) - (tasarruf_orani * 25)
    skor = max(0, min(100, skor * 100 / 85))
    return round(skor, 2)


def risk_etiketi(skor: float) -> str:
    if skor < 35:
        return "Dusuk Risk"
    elif skor < 65:
        return "Orta Risk"
    return "Yuksek Risk"


def model_ile_tahmin_yap(data: pd.DataFrame, model_file: str = MODEL_FILE) -> pd.DataFrame:
    if not os.path.exists(model_file):
        print("Model dosyası bulunamadı. Önce train_model.py çalıştırılmalı.")
        return data

    model = joblib.load(model_file)
    X = data[["gelir", "gider", "tasarruf", "borc"]]
    tahminler = model.predict(X)
    data["ml_risk_tahmini"] = tahminler
    return data


def grafik_olustur(data: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    plt.bar(data.index, data["gider"])
    plt.title("Kullanicilarin Gider Dagilimi")
    plt.xlabel("Kayit No")
    plt.ylabel("Gider")
    plt.tight_layout()
    plt.savefig("gider_grafigi.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(data.index, data["risk_skoru"])
    plt.title("Risk Skorlari")
    plt.xlabel("Kayit No")
    plt.ylabel("Risk Skoru")
    plt.tight_layout()
    plt.savefig("risk_skoru_grafigi.png")
    plt.close()


def ozet_yazdir(data: pd.DataFrame):
    print("\n--- Finansal Veri Özeti ---")
    print(data.head())
    print("\nToplam Gelir:", data["gelir"].sum())
    print("Toplam Gider:", data["gider"].sum())
    print("Toplam Tasarruf:", data["tasarruf"].sum())
    print("Toplam Borç:", data["borc"].sum())
    print("Ortalama Risk Skoru:", round(data["risk_skoru"].mean(), 2))

    print("\nRisk Dagilimi:")
    print(data["risk_seviyesi"].value_counts())

    if "ml_risk_tahmini" in data.columns:
        print("\nML Model Tahmin Dagilimi:")
        print(data["ml_risk_tahmini"].value_counts())


def main():
    data = veriyi_yukle(CSV_FILE)
    sqlite_kaydet(data)

    data["risk_skoru"] = data.apply(risk_skoru_hesapla, axis=1)
    data["risk_seviyesi"] = data["risk_skoru"].apply(risk_etiketi)

    data = model_ile_tahmin_yap(data)
    grafik_olustur(data)
    ozet_yazdir(data)

    data.to_csv("analiz_sonuclari.csv", index=False)
    print("\nAnaliz tamamlandı.")
    print("Olusan dosyalar: finance.db, gider_grafigi.png, risk_skoru_grafigi.png, analiz_sonuclari.csv")


if __name__ == "__main__":
    main()


