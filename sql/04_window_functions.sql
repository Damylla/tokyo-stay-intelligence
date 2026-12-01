WITH neighbourhood_stats AS (

    SELECT
        neighbourhood_cleansed AS neighbourhood,
        COUNT(*) AS listing_count,

        PERCENTILE_CONT(0.5)
        WITHIN GROUP (
            ORDER BY price_numeric
        )::NUMERIC AS median_price

    FROM public.listings

    GROUP BY neighbourhood_cleansed
    HAVING COUNT(*) >= 100
)

SELECT
    neighbourhood,
    listing_count,
    ROUND(median_price, 2) AS median_price,

    RANK() OVER (
        ORDER BY median_price DESC
    ) AS price_rank,

    DENSE_RANK() OVER (
        ORDER BY median_price DESC
    ) AS dense_price_rank

FROM neighbourhood_stats

ORDER BY price_rank, neighbourhood;

WITH ranked_listings AS (
    SELECT
        id,
        neighbourhood_cleansed AS neighbourhood,
        room_type,
        accommodates,
        price_numeric,

        ROW_NUMBER() OVER (
            PARTITION BY neighbourhood_cleansed
            ORDER BY price_numeric DESC, id
        ) AS listing_rank

    FROM public.listings
)

SELECT *
FROM ranked_listings
WHERE listing_rank <= 3
ORDER BY neighbourhood, listing_rank;

WITH price_segments AS (

    SELECT
        id,
        price_numeric,
        accommodates,
        amenities_count,
        host_is_superhost,

        NTILE(4) OVER (
            ORDER BY price_numeric, id
        ) AS price_quartile

    FROM public.listings
)

SELECT

    CASE price_quartile
        WHEN 1 THEN 'Budget'
        WHEN 2 THEN 'Economy'
        WHEN 3 THEN 'Mid-range'
        WHEN 4 THEN 'Premium'
    END AS price_segment,

    COUNT(*) AS listing_count,

    MIN(price_numeric) AS minimum_price,
    MAX(price_numeric) AS maximum_price,

    ROUND(AVG(price_numeric), 2)
        AS average_price,

    ROUND(AVG(accommodates), 2)
        AS average_capacity,

    ROUND(AVG(amenities_count), 2)
        AS average_amenities,

    ROUND(AVG(host_is_superhost) * 100, 2)
        AS superhost_pct

FROM price_segments

GROUP BY price_quartile

ORDER BY price_quartile;

WITH host_counts AS (
    SELECT
        host_id,
        COUNT(*) AS listing_count
    FROM public.listings
    GROUP BY host_id
)

SELECT
    host_id,
    listing_count,

    ROW_NUMBER() OVER (
        ORDER BY listing_count DESC, host_id
    ) AS host_rank,

    ROUND(
        listing_count * 100.0 /
        SUM(listing_count) OVER (),
        4
    ) AS listing_share_pct,

    ROUND(
        SUM(listing_count) OVER (
            ORDER BY listing_count DESC, host_id
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) * 100.0 /
        SUM(listing_count) OVER (),
        4
    ) AS cumulative_share_pct

FROM host_counts
ORDER BY host_rank
LIMIT 20;