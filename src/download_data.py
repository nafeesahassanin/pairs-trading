# import module
import yfinance as yf

# create tickers
TICKERS =  ["JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "TFC"]
START = "2016-01-01"

prices = yf.download(TICKERS, start=START,auto_adjust=True)["Close"]
prices = prices.dropna()
prices.to_csv("data/prices.csv")

print(prices.shape)
print(prices.head())
print(prices.tail())
