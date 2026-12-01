WITH room_stats AS (

    SELECT
        room_type,

        COUNT(*) FILTER (
            WHERE host_is_superhost = 1
        ) AS superhost_count,

        COUNT(*) FILTER (
            WHERE host_is_superhost = 0
        ) AS regular_host_count,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)
        FILTER (
            WHERE host_is_superhost = 1
        ) AS superhost_median,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)
        FILTER (
            WHERE host_is_superhost = 0
        ) AS regular_host_median

    FROM public.listings
    GROUP BY room_type
)

SELECT
    room_type,
    superhost_count,
    regular_host_count,

    ROUND(superhost_median::NUMERIC, 2)
        AS superhost_median,

    ROUND(regular_host_median::NUMERIC, 2)
        AS regular_host_median,

    ROUND(
        (
            superhost_median::NUMERIC /
            NULLIF(regular_host_median::NUMERIC, 0)
            - 1
        ) * 100,
        2
    ) AS superhost_premium_pct

FROM room_stats

ORDER BY superhost_premium_pct DESC NULLS LAST;

WITH kitchen_stats AS (

    SELECT
        room_type,

        COUNT(*) FILTER (
            WHERE has_kitchen = 1
        ) AS with_kitchen_count,

        COUNT(*) FILTER (
            WHERE has_kitchen = 0
        ) AS without_kitchen_count,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)
        FILTER (
            WHERE has_kitchen = 1
        ) AS with_kitchen_median,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)
        FILTER (
            WHERE has_kitchen = 0
        ) AS without_kitchen_median

    FROM public.listings
    GROUP BY room_type
)

SELECT
    room_type,
    with_kitchen_count,
    without_kitchen_count,

    ROUND(with_kitchen_median::NUMERIC, 2)
        AS with_kitchen_median,

    ROUND(without_kitchen_median::NUMERIC, 2)
        AS without_kitchen_median,

    ROUND(
        (
            with_kitchen_median::NUMERIC /
            NULLIF(without_kitchen_median::NUMERIC, 0)
            - 1
        ) * 100,
        2
    ) AS kitchen_premium_pct

FROM kitchen_stats

ORDER BY kitchen_premium_pct DESC NULLS LAST;

WITH comparable_groups AS (

    SELECT
        neighbourhood_cleansed,
        room_type,
        accommodates,

        COUNT(*) AS group_size,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (
            ORDER BY price_numeric
        )::NUMERIC AS benchmark_price

    FROM public.listings

    GROUP BY
        neighbourhood_cleansed,
        room_type,
        accommodates

    HAVING COUNT(*) >= 30
),

listing_comparison AS (

    SELECT
        l.id,
        l.neighbourhood_cleansed AS neighbourhood,
        l.room_type,
        l.accommodates,
        l.price_numeric,

        c.group_size,
        c.benchmark_price,

        ROUND(
            (
                l.price_numeric /
                NULLIF(c.benchmark_price, 0) - 1
            ) * 100,
            2
        ) AS price_difference_pct

    FROM public.listings AS l

    JOIN comparable_groups AS c
        ON l.neighbourhood_cleansed =
           c.neighbourhood_cleansed
        AND l.room_type = c.room_type
        AND l.accommodates = c.accommodates
)

SELECT
    *,

    CASE
        WHEN price_difference_pct > 20
            THEN 'Above benchmark'

        WHEN price_difference_pct < -20
            THEN 'Below benchmark'

        ELSE 'Near benchmark'

    END AS price_position

FROM listing_comparison

ORDER BY ABS(price_difference_pct) DESC, id

LIMIT 20;