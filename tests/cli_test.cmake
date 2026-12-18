string(RANDOM LENGTH 16 suffix)
set(work "${CMAKE_CURRENT_BINARY_DIR}/cli-${suffix}")
file(MAKE_DIRECTORY "${work}")

function(check_image name extension)
    set(output "${work}/${name}.${extension}")
    execute_process(COMMAND "${PROGRAM}" "${SAMPLES}/colors.png" "${output}" ${ARGN}
                    RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "Conversion failed for ${name}: ${status}")
    endif()
    execute_process(COMMAND "${COMPARE}" "${SAMPLES}/${name}.png" "${output}"
                    RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "Image comparison failed for ${name}: ${status}")
    endif()
endfunction()

check_image(gray png)
check_image(gray PNG)
check_image(blur Png blur 4)
check_image(blur pNg blur cpu)

file(WRITE "${work}/corrupt.png" "invalid image data")
execute_process(COMMAND "${PROGRAM}" "${work}/corrupt.png" "${work}/result.png"
                RESULT_VARIABLE status)
if(NOT status STREQUAL "1" OR EXISTS "${work}/result.png")
    message(FATAL_ERROR "Expected corrupt input to fail without writing a file")
endif()
file(REMOVE_RECURSE "${work}")
