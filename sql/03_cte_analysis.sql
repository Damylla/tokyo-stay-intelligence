WITH neighbourhood_stats AS (

    SELECT
        neighbourhood_cleansed,
        COUNT(*) AS listing_count,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (
            ORDER BY price_numeric
        )::NUMERIC AS neighbourhood_median

    FROM public.listings

    GROUP BY neighbourhood_cleansed

    HAVING COUNT(*) >= 100
)

SELECT
    l.id,
    l.neighbourhood_cleansed AS neighbourhood,
    l.room_type,
    l.accommodates,
    l.price_numeric,

    ROUND(n.neighbourhood_median, 2)
        AS neighbourhood_median,

    ROUND(
        (
            l.price_numeric /
            n.neighbourhood_median - 1
        ) * 100,
        2
    ) AS price_premium_pct

FROM public.listings AS l

JOIN neighbourhood_stats AS n
    ON l.neighbourhood_cleansed =
       n.neighbourhood_cleansed

ORDER BY price_premium_pct DESC

LIMIT 10;

WITH host_sizes AS (

    SELECT
        host_id,
        COUNT(*) AS portfolio_size

    FROM public.listings

    GROUP BY host_id
),

segmented_listings AS (

    SELECT
        l.*,

        CASE
            WHEN h.portfolio_size = 1
                THEN 'Single-listing host'

            WHEN h.portfolio_size <= 5
                THEN 'Small portfolio'

            WHEN h.portfolio_size <= 20
                THEN 'Medium portfolio'

            ELSE 'Large portfolio'

        END AS host_segment

    FROM public.listings AS l

    JOIN host_sizes AS h
        ON l.host_id = h.host_id
)

SELECT
    host_segment,

    COUNT(DISTINCT host_id) AS total_hosts,

    COUNT(*) AS total_listings,

    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM public.listings),
        2
    ) AS listing_share_pct,

    ROUND(AVG(price_numeric), 2)
        AS average_price,

    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (
            ORDER BY price_numeric
        )::NUMERIC,
        2
    ) AS median_price

FROM segmented_listings

GROUP BY host_segment

ORDER BY total_listings DESC;

WITH top_hosts AS (

    SELECT
        host_id,
        COUNT(*) AS listing_count

    FROM public.listings

    GROUP BY host_id

    ORDER BY listing_count DESC, host_id

    LIMIT 10
)

SELECT
    SUM(listing_count) AS top_10_listings,

    (SELECT COUNT(*) FROM public.listings)
        AS total_market_listings,

    ROUND(
        SUM(listing_count) * 100.0 /
        (SELECT COUNT(*) FROM public.listings),
        2
    ) AS top_10_market_share_pct

FROM top_hosts;