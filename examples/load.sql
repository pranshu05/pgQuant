-- Run from the repository root in psql. A temporary table cannot overwrite user data.
CREATE TEMP TABLE prices (
    symbol text NOT NULL,
    date date NOT NULL,
    price double precision NOT NULL CHECK (price > 0),
    PRIMARY KEY (symbol, date)
);
\copy prices (symbol, date, price) FROM 'examples/prices.csv' WITH (FORMAT csv, HEADER true)
