import ee

def process_modis_lst(region, date):
    """Processes MODIS LST and Optical Depth (0.47μm) for a given date."""    

    # Convert date to string format inside Earth Engine
    # start_date = date.format("YYYY-MM-dd")
    # end_date = date.advance(1, "day").format("YYYY-MM-dd")
    start_date = date.advance(-2, "day")
    end_date = date.advance(3, "day")


    # MODIS Land Surface Temperature (MOD11A1)
    modis_lst = ee.ImageCollection("MODIS/061/MOD11A1") \
        .filterBounds(region) \
        .filterDate(start_date, end_date) \
        .select("LST_Day_1km")

    lst_image = modis_lst.mean().multiply(0.02).subtract(273.15).rename("MODIS_LST")

    # MODIS Aerosol Optical Depth at 0.47 μm (MCD19A2_GRANULES)
    modis_aod = ee.ImageCollection("MODIS/061/MCD19A2_GRANULES") \
        .filterBounds(region) \
        .filterDate(start_date, end_date) \
        .select("Optical_Depth_047")

    aod_image = modis_aod.mean().rename("Optical_Depth_047")

    # Combine both into a single image
    combined = lst_image.addBands(aod_image).toFloat()

    return combined



