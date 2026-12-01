-- Tokyo Stay Intelligence
-- PostgreSQL database schema

CREATE TABLE IF NOT EXISTS public.listings (

    id BIGINT PRIMARY KEY,
    host_id BIGINT NOT NULL,

    neighbourhood_cleansed TEXT NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,

    property_type TEXT NOT NULL,
    room_type TEXT NOT NULL,

    accommodates INTEGER NOT NULL,
    bedrooms INTEGER,
    beds INTEGER,

    host_is_superhost SMALLINT NOT NULL
        CHECK (host_is_superhost IN (0, 1)),

    host_listings_count INTEGER NOT NULL,
    hosts_time_as_host_years INTEGER NOT NULL,

    host_identity_verified SMALLINT NOT NULL
        CHECK (host_identity_verified IN (0, 1)),

    minimum_nights INTEGER,

    availability_365 INTEGER NOT NULL
        CHECK (availability_365 BETWEEN 0 AND 365),

    number_of_reviews INTEGER NOT NULL,

    review_scores_rating DOUBLE PRECISION,
    reviews_per_month DOUBLE PRECISION,

    bathroom_count DOUBLE PRECISION,

    is_shared_bathroom SMALLINT
        CHECK (is_shared_bathroom IN (0, 1)),

    amenities_count INTEGER NOT NULL,

    has_wifi SMALLINT NOT NULL
        CHECK (has_wifi IN (0, 1)),

    has_air_conditioning SMALLINT NOT NULL
        CHECK (has_air_conditioning IN (0, 1)),

    has_kitchen SMALLINT NOT NULL
        CHECK (has_kitchen IN (0, 1)),

    has_washer SMALLINT NOT NULL
        CHECK (has_washer IN (0, 1)),

    has_tv SMALLINT NOT NULL
        CHECK (has_tv IN (0, 1)),

    has_heating SMALLINT NOT NULL
        CHECK (has_heating IN (0, 1)),

    has_bathtub SMALLINT NOT NULL
        CHECK (has_bathtub IN (0, 1)),

    has_parking SMALLINT NOT NULL
        CHECK (has_parking IN (0, 1)),

    has_workspace SMALLINT NOT NULL
        CHECK (has_workspace IN (0, 1)),

    has_refrigerator SMALLINT NOT NULL
        CHECK (has_refrigerator IN (0, 1)),

    has_self_checkin SMALLINT NOT NULL
        CHECK (has_self_checkin IN (0, 1)),

    has_bidet SMALLINT NOT NULL
        CHECK (has_bidet IN (0, 1)),

    has_rice_maker SMALLINT NOT NULL
        CHECK (has_rice_maker IN (0, 1)),

    has_microwave SMALLINT NOT NULL
        CHECK (has_microwave IN (0, 1)),

    price_numeric NUMERIC NOT NULL
        CHECK (price_numeric > 0),

    price_log DOUBLE PRECISION NOT NULL

);