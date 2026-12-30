# Monthly check-in

Runs the plan from the simulator (`../index.html`) against real balances. Your first check-in locks in
100,000 paths per approach. Each month after that it shows which paths are still alive, simulates forward from today,
and says how much of the mortgage payment to take from
investments and how much from savings.

## Run it on a NAS

Needs Docker with Compose on a 64-bit NAS (Intel/AMD or ARM).

1. Copy this `checkin` folder to the NAS.
2. Copy `.env.example` to `.env`, set `APP_PASSWORD`, and add Trading 212 keys if you want balances pulled.
3. In the folder, run `docker compose up -d --build`.
4. Open `http://<nas-address>:8484`, enter your real numbers in Plan settings, and check in.

The locked paths take about 360 MB of disk.

Traffic is plain HTTP, so keep it on your home network or behind a VPN. Do not forward the port.

## Balances

- **Trading 212**: read from the official API (Invest and Stocks ISA only). The app only calls the account summary.
- **AJ Bell**: typed in, or read from a portfolio CSV. AJ Bell offers its API to approved firms, not to customers.
- **Savings**: typed in.

Cash inside a broker counts as savings.

## How it differs from the simulator

- The bucket rule (called Cash buffer here) looks at the return of the month that is about to happen. The app uses last month's.
- Tax on savings interest can be set. It defaults to 0, as in the simulator.
- Investment charges, capital gains tax and inflation are still ignored.

`tests/test_engine.py` checks the engine against the simulator's own code, path for path.

## Each month

Everything is on one page, in order: last month, this month's balances (and how much of the payment comes from your
income), which paths are alive, and where to withdraw the rest from. Press "I've done this" to finish the month. The page
stays on a month until you do, then moves to the next one. Projections use this month's income figure, then the typical
month in Plan settings.

## Alive and dead paths

At each check-in, a path whose pot is too far from the real one is dead for good. The allowance starts at 5% and grows
with the square root of time to 15%, because a fixed one kills nearly everything within two years. Extra mortgage
payments are added back first, and income beyond what the lock assumed is taken off, so neither kills paths. Correcting your only check-in locks again;
after a second one, only the tick box in Plan settings does.

## Back up and update

Data is one SQLite file in the `checkin-data` volume. Copy it out with
`docker compose cp checkin:/data/checkin.db .`, or use Download as CSV in the app.
To update, replace the folder (keep `.env`) and run `docker compose up -d --build` again.

## Tests

`pip install -r requirements.txt pytest && python -m pytest`
