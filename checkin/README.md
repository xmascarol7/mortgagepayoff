# Monthly check-in

Runs the plan from the simulator (`../index.html`) against real balances. Each month it shows where you are
against the original paths, simulates forward from today, and says how much of the mortgage payment to take from
investments and how much from savings.

## Run it on a NAS

Needs Docker with Compose on a 64-bit NAS (Intel/AMD or ARM).

1. Copy this `checkin` folder to the NAS.
2. Copy `.env.example` to `.env`, set `APP_PASSWORD`, and add Trading 212 keys if you want balances pulled.
3. In the folder, run `docker compose up -d --build`.
4. Open `http://<nas-address>:8484`, enter your real numbers in Plan settings, and check in.

Traffic is plain HTTP, so keep it on your home network or behind a VPN. Do not forward the port.

## Balances

- **Trading 212**: read from the official API (Invest and Stocks ISA only). The app only calls the account summary.
- **AJ Bell**: typed in, or read from a portfolio CSV. AJ Bell offers its API to approved firms, not to customers.
- **Savings**: typed in.

Cash inside a broker counts as savings.

## How it differs from the simulator

- The bucket rule there looks at the return of the month that is about to happen. Here it uses last month's.
- Tax on savings interest can be set. It defaults to 0, as in the simulator.
- Investment charges, capital gains tax and inflation are still ignored.

`tests/test_engine.py` checks the engine against the simulator's own code, path for path.

## Back up and update

Data is one SQLite file in the `checkin-data` volume. Copy it out with
`docker compose cp checkin:/data/checkin.db .`, or use Download as CSV in the app.
To update, replace the folder (keep `.env`) and run `docker compose up -d --build` again.

## Tests

`pip install -r requirements.txt pytest && python -m pytest`
