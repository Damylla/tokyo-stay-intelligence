-- Tokyo Stay Intelligence
-- Database indexing strategy

CREATE INDEX IF NOT EXISTS idx_listings_host_id
ON public.listings (host_id);

CREATE INDEX IF NOT EXISTS idx_listings_neighbourhood
ON public.listings (neighbourhood_cleansed);

CREATE INDEX IF NOT EXISTS idx_listings_price
ON public.listings (price_numeric);

CREATE INDEX IF NOT EXISTS idx_listings_comparable_group
ON public.listings (
    neighbourhood_cleansed,
    room_type,
    accommodates
);

ANALYZE public.listings;