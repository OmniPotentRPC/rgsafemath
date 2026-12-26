# Build librgsafemath with the shared Cargo helper and stage the archive.
include("${RGSAFEMATH_TARGET_FILE}")

set(target "${RGSAFEMATH_RECORDED_TARGET}")
get_filename_component(manifest_dir "${RGSAFEMATH_MANIFEST}" DIRECTORY)
get_filename_component(stage_dir "${RGSAFEMATH_STAGED}" DIRECTORY)
file(MAKE_DIRECTORY "${stage_dir}")

if(target STREQUAL "")
  unset(ENV{CARGO_BUILD_TARGET})
else()
  set(ENV{CARGO_BUILD_TARGET} "${target}")
endif()

# The helper builds the shared library beside the static archive.
# On Linux it keeps only the rgsafemath_ functions global in that archive.
set(cmd
  "${RGSAFEMATH_PYTHON}"
  "${manifest_dir}/scripts/meson_cargo_build.py"
  --cargo "${RGSAFEMATH_CARGO}"
  --manifest "${RGSAFEMATH_MANIFEST}"
  --package rgsafemath-capi
  --target-dir "${RGSAFEMATH_TARGET_DIR}"
  --profile "${RGSAFEMATH_PROFILE}"
  --locked tracked-or-sdist
  --static-name "${RGSAFEMATH_LIB_NAME}"
  --out-static "${RGSAFEMATH_STAGED}"
  --shared-name "${RGSAFEMATH_SHARED_NAME}"
  --out-shared "${stage_dir}/${RGSAFEMATH_SHARED_NAME}"
)
if(RGSAFEMATH_OBJCOPY AND RGSAFEMATH_NM)
  list(APPEND cmd
    --localize-prefix rgsafemath_
    --objcopy "${RGSAFEMATH_OBJCOPY}"
    --nm "${RGSAFEMATH_NM}"
  )
endif()

execute_process(
  COMMAND ${cmd}
  WORKING_DIRECTORY "${manifest_dir}"
  RESULT_VARIABLE status
)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Cargo failed with status ${status}.")
endif()
if(NOT EXISTS "${RGSAFEMATH_STAGED}")
  message(FATAL_ERROR "Cargo did not write ${RGSAFEMATH_STAGED}.")
endif()
