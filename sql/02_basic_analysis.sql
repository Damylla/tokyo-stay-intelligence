SELECT
    COUNT(*) AS total_listings,
    COUNT(DISTINCT host_id) AS total_hosts,
    ROUND(AVG(price_numeric), 2) AS average_price,
    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)::NUMERIC,
        2
    ) AS median_price,
    ROUND(AVG(accommodates), 2) AS average_capacity,
    ROUND(AVG(amenities_count), 2) AS average_amenities
FROM public.listings;

SELECT
    room_type,
    COUNT(*) AS listing_count,

    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM public.listings),
        2
    ) AS market_share_pct,

    ROUND(AVG(price_numeric), 2) AS average_price,

    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)::NUMERIC,
        2
    ) AS median_price,

    ROUND(AVG(accommodates), 2) AS average_capacity

FROM public.listings
GROUP BY room_type
ORDER BY median_price DESC;

SELECT
    neighbourhood_cleansed AS neighbourhood,
    COUNT(*) AS listing_count,
    COUNT(DISTINCT host_id) AS unique_hosts,

    ROUND(AVG(price_numeric), 2) AS average_price,

    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)::NUMERIC,
        2
    ) AS median_price

FROM public.listings

GROUP BY neighbourhood_cleansed

HAVING COUNT(*) >= 100

ORDER BY median_price DESC

LIMIT 10;

SELECT
    host_id,
    COUNT(*) AS listing_count,

    COUNT(DISTINCT neighbourhood_cleansed)
        AS neighbourhood_count,

    ROUND(AVG(price_numeric), 2)
        AS average_price,

    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY price_numeric)::NUMERIC,
        2
    ) AS median_price

FROM public.listings

GROUP BY host_id

ORDER BY listing_count DESC, host_id

LIMIT 10;