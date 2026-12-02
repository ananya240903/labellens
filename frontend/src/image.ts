// Shrink a photo on the phone before uploading it. A phone photo is 3-6 MB
// and 12+ megapixels; the OCR needs no more than ~2000 px on the long side, so
// sending less is much faster on mobile data. createImageBitmap applies the
// EXIF rotation, so the pixels we send are already upright.

const MAX_SIDE = 2000
const SMALL_ENOUGH_BYTES = 1_500_000

export async function prepareImage(file: Blob, maxSide = MAX_SIDE): Promise<Blob> {
  if (typeof createImageBitmap !== 'function') return file // very old browser: send as is
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
    const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height))
    if (scale === 1 && file.size <= SMALL_ENOUGH_BYTES) {
      bitmap.close()
      return file
    }
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(bitmap.width * scale)
    canvas.height = Math.round(bitmap.height * scale)
    canvas.getContext('2d')?.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    bitmap.close()
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9))
    return blob ?? file
  } catch {
    return file // unreadable here (e.g. HEIC on some browsers): let the server decide
  }
}
