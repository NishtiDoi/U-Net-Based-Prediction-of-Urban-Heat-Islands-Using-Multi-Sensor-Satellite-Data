import ee

def mask_s2_clouds(image):
    qa = image.select("QA60")
    cloud_mask = qa.bitwiseAnd(1 << 10).eq(0).And(
                 qa.bitwiseAnd(1 << 11).eq(0))  # Bit 10: opaque clouds, Bit 11: cirrus

    # Apply mask and remove QA60
    return image.updateMask(cloud_mask)

def bilinear_fill(image):
    """Fills cloud-masked gaps using focal mean (approx. bilinear interpolation)."""
    filled = image.unmask().focal_mean(radius=1, units='pixels', iterations=1)
    return image.unmask(filled)


def compute_ndvi(image):
    """Computes NDVI using Red (B4) & NIR (B8) bands."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return image.addBands(ndvi)

def compute_albedo(image):
    """Computes Albedo using Blue (B2), Red (B4), and NIR (B8)."""
    albedo = image.expression(
        "(0.3 * B2 + 0.3 * B4 + 0.4 * B8)", 
        {"B2": image.select("B2"), "B4": image.select("B4"), "B8": image.select("B8")}
    ).rename("Albedo")
    return image.addBands(albedo)

def compute_ndbi(image):
    """Computes NDBI using SWIR (B11) & NIR (B8)."""
    ndbi = image.normalizedDifference(["B11", "B8"]).rename("NDBI")
    return image.addBands(ndbi)

def process_sentinel2(region, date):
    """Fetches Sentinel-2 NDVI, Albedo, B11, and NDBI for a given date, interpolating if missing."""

    bands = ["B2", "B4", "B8", "B11","QA60"]

    s2_exact = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
        .filterBounds(region) \
        .filterDate(date, date.advance(1, "day")) \
        .select(bands) \
        .map(mask_s2_clouds) \
        .select(["B2", "B4", "B8", "B11"]) 

    count = s2_exact.size()

    def get_existing():
        s2 = s2_exact.median()
        s2 = compute_ndvi(s2)
        s2 = compute_albedo(s2)
        s2 = compute_ndbi(s2)
        return s2

    def interpolate():
        start_date = date.advance(-5, "day")
        end_date = date.advance(5, "day")

        s2_nearby = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
            .filterBounds(region) \
            .filterDate(start_date, end_date) \
            .select(bands) \
            .map(mask_s2_clouds) \
            .select(["B2", "B4", "B8", "B11"])

        interpolated = s2_nearby.median()
        interpolated = compute_ndvi(interpolated)
        interpolated = compute_albedo(interpolated)
        interpolated = compute_ndbi(interpolated)
        return interpolated

    final_image = ee.Image(ee.Algorithms.If(count.gt(0), get_existing(), interpolate()))
    
    # Apply bilinear-style fill to reduce gaps
    return bilinear_fill(final_image).toFloat()

    #     return ee.Image(interpolated)

    # result = ee.Algorithms.If(count.gt(0), get_existing(), interpolate())
    # return ee.Image(result).toFloat()




